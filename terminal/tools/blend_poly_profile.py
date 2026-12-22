"""tools/blend_poly_profile.py - blend strata-poly expert profiles ("layer expert count" text), for example a Linger
workload's with the shipped one.

strata-poly's `--expert-profile FILE` is a text file of "layer expert count" lines (src/poly/engine.cpp read_profile).
The engine reads it to choose the experts it caches, and it writes the same file back as the counts it read plus
the experts this run used: at exit, and in --serve after an answer at most every 10 s.  So a file a server has
used for a while is the shipped counts plus that server's work, and the shipped counts, which are usually much
larger, still decide most of the ranking.  This tool takes the work apart and puts it back with a weight.

    python tools/blend_poly_profile.py delta SAVED START --out WORK.txt [--clamp] [--n-layers L --n-expert E]
    python tools/blend_poly_profile.py blend BASE.txt[:W] WORK.txt[:W] [...] --out NEW.txt
                                             [--total base|N] [--n-layers L --n-expert E] [--force]

`delta`: the counts SAVED (a file a server wrote back) has above START (the file it started from), pair by pair -
what that run used.  A pair with fewer counts than in START means SAVED is not START plus a run; that is an error
unless --clamp (then it counts 0).  With --n-layers / --n-expert both files first drop the pairs the engine would
drop (layer or expert out of range), as it does when it reads them.

`blend`: each input becomes a distribution (its counts / its total), times its weight (default 1; the weights are
then scaled to sum to 1).  A pair's count is round(score x total) and at least 1 for any pair an input counts.  The
total is the first input's (`--total base`, the default), so that the counts the engine starts from are as large
as before against what a run adds; `--total N` sets it.

For example, a profile in which the Linger work counts 40%:

    cp expert-profile.txt work.txt          # point the server at work.txt (--expert-profile), use Linger, stop it
    python tools/blend_poly_profile.py delta work.txt expert-profile.txt --out linger.txt
    python tools/blend_poly_profile.py blend expert-profile.txt:0.6 linger.txt:0.4 --out expert-profile-linger.txt

Then point --expert-profile at expert-profile-linger.txt.  A running server writes its own --expert-profile file
back, so write the result to a new file (the tool will not overwrite an input without --force) and change the
server's setting while it is stopped.  The output is the same for the same inputs: lines in layer, then expert,
order, written to a temporary file and renamed into place.  Qwen4's MTP block is a layer of its own after the
model's (blk.40 of a 40-layer model), so with --n-layers count it: 41 there.
"""
import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

MAX_TOTAL = 1 << 62   # the engine reads counts as long long


class ProfileError(Exception):
    pass


def read_counts(path, n_layers=None, n_expert=None, filter_range=False):
    """{(layer, expert): count} from a "layer expert count" file, strictly: every line that is not blank has exactly
    three integers, a count above 0, and no pair twice.  CRLF and trailing whitespace are fine.  With n_layers /
    n_expert, a pair out of range is an error, or with filter_range dropped as the engine drops it."""
    out = {}
    with open(path, "rb") as f:
        data = f.read()
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as e:
        raise ProfileError(f"{path}: not a text profile ({e})")
    for no, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 3:
            raise ProfileError(f"{path}:{no}: expected 'layer expert count', got {line.strip()!r}")
        try:
            layer, expert, count = (int(p, 10) for p in parts)
        except ValueError:
            raise ProfileError(f"{path}:{no}: expected three integers, got {line.strip()!r}")
        if layer < 0 or expert < 0:
            raise ProfileError(f"{path}:{no}: negative layer or expert")
        if count <= 0:
            raise ProfileError(f"{path}:{no}: count {count} (the engine ignores counts of 0 or less)")
        if count >= MAX_TOTAL:
            raise ProfileError(f"{path}:{no}: count {count} is too large")
        if (n_layers is not None and layer >= n_layers) or (n_expert is not None and expert >= n_expert):
            if filter_range:
                continue
            raise ProfileError(f"{path}:{no}: pair ({layer}, {expert}) is outside {n_layers} layers x {n_expert} experts")
        if (layer, expert) in out:
            raise ProfileError(f"{path}:{no}: pair ({layer}, {expert}) appears twice")
        out[(layer, expert)] = count
    return out


def format_counts(counts):
    return "".join(f"{l} {e} {n}\n" for (l, e), n in sorted(counts.items()) if n > 0)


def write_counts(path, counts):
    """Atomically: a temporary file in the same folder, flushed to disk, then renamed over `path`."""
    path = Path(path)
    text = format_counts(counts)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent.resolve()))
    try:
        with os.fdopen(fd, "w", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def parse_weighted(spec):
    """PATH or PATH:WEIGHT (a Windows drive letter's colon is not followed by a number)."""
    head, sep, tail = spec.rpartition(":")
    if sep and head:
        try:
            return head, float(tail)
        except ValueError:
            pass
    return spec, 1.0


def delta(saved, start, clamp=False):
    out, short = {}, []
    for pair in sorted(set(saved) | set(start)):
        d = saved.get(pair, 0) - start.get(pair, 0)
        if d < 0:
            short.append(pair)
            continue
        if d > 0:
            out[pair] = d
    if short and not clamp:
        l, e = short[0]
        raise ProfileError(f"{len(short)} pairs have fewer counts than in START (first: layer {l} expert {e}): SAVED is "
                           "not START plus a run.  --clamp counts them 0")
    return out, len(short)


def blend(inputs, total=None):
    """inputs: [(counts, weight)].  Returns the blended counts; `total`: the output's (default: the first input's)."""
    if not inputs:
        raise ProfileError("nothing to blend")
    wsum = 0.0
    for counts, w in inputs:
        if not math.isfinite(w) or w <= 0:
            raise ProfileError(f"weight {w}: weights are finite and above 0")
        if not counts or sum(counts.values()) <= 0:
            raise ProfileError("an input counts nothing")
        wsum += w
    if total is None:
        total = sum(inputs[0][0].values())
    if total <= 0 or total >= MAX_TOTAL:
        raise ProfileError(f"total {total} is out of range")
    score = {}
    for counts, w in inputs:
        t = float(sum(counts.values()))
        for pair, n in counts.items():
            score[pair] = score.get(pair, 0.0) + (w / wsum) * (n / t)
    return {pair: max(1, int(math.floor(s * total + 0.5))) for pair, s in score.items()}


def same_file(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return Path(a).resolve() == Path(b).resolve()


def guard_out(out, inputs, force):
    for p in inputs:
        if Path(out).exists() and same_file(out, p) and not force:
            raise ProfileError(f"--out {out} is an input; write a new file (a running server rewrites its own "
                               "--expert-profile anyway), or pass --force")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("delta", help="the counts SAVED has above START: what a run added")
    d.add_argument("saved")
    d.add_argument("start")
    d.add_argument("--clamp", action="store_true", help="count a pair with fewer counts than in START as 0")
    b = sub.add_parser("blend", help="a weighted blend of profiles, each as a distribution")
    b.add_argument("inputs", nargs="+", help="PROFILE or PROFILE:WEIGHT; the first is the base")
    b.add_argument("--total", default="base", help="the output's total count: base (the first input's) or a number")
    for p in (d, b):
        p.add_argument("--out", required=True)
        p.add_argument("--n-layers", type=int)
        p.add_argument("--n-expert", type=int)
        p.add_argument("--force", action="store_true", help="allow --out to be one of the inputs")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "delta":
            guard_out(a.out, [a.saved, a.start], a.force)
            rng = a.n_layers is not None or a.n_expert is not None
            saved = read_counts(a.saved, a.n_layers, a.n_expert, filter_range=rng)
            start = read_counts(a.start, a.n_layers, a.n_expert, filter_range=rng)
            out, short = delta(saved, start, a.clamp)
            if not out:
                raise ProfileError("SAVED adds nothing to START")
            write_counts(a.out, out)
            note = f", {short} pairs below START counted 0" if short else ""
            print(f"wrote {a.out}: {len(out)} pairs, {sum(out.values())} counts{note}")
        else:
            specs = [parse_weighted(s) for s in a.inputs]
            guard_out(a.out, [p for p, _ in specs], a.force)
            inputs = [(read_counts(p, a.n_layers, a.n_expert), w) for p, w in specs]
            if a.total == "base":
                total = None
            else:
                try:
                    total = int(a.total, 10)
                except ValueError:
                    raise ProfileError(f"--total {a.total}: base or a whole number")
            out = blend(inputs, total)
            write_counts(a.out, out)
            back = read_counts(a.out)
            if back != out:
                raise ProfileError(f"{a.out}: the counts did not survive the round trip")
            print(f"wrote {a.out}: {len(out)} pairs, {sum(out.values())} counts from {len(inputs)} profiles")
    except (ProfileError, OSError) as e:
        print(f"blend_poly_profile: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
