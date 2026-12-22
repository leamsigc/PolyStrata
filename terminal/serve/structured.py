"""JSON response formats at the HTTP boundary: constrained decoding when the engine supports it,
otherwise prompt once and validate before delivery.

Failed generations on the prompt-and-validate path are errors, never silently retried or returned as
successful structured output.

`jsonschema` is optional (no new hard dependency of the server): json_object needs only the standard library, and
json_schema is checked against its schema when the package is installed - without it, only that the answer is one
JSON object, and the server says so once.
"""
import copy
import hashlib
import json
import threading


class StructuredOutputError(RuntimeError):
    pass


class _ObjectOnly:
    """The validator for json_object, and for json_schema without jsonschema: one JSON object."""

    def iter_errors(self, value):
        if not isinstance(value, dict):
            yield _ObjectError()


class _ObjectError:
    absolute_path = ()
    message = "the answer is not a JSON object"


class _FormatValidator:
    """Thin wrapper carrying constrained-decoding grammar metadata alongside any inner validator
    (_ObjectOnly, jsonschema validator, or _Repairing) without monkey-patching third-party instances."""

    def __init__(self, inner, *, grammar_kind: str, grammar_schema: dict,
                 grammar_schema_json: str, grammar_strict: bool, grammar_gid: str):
        self.inner = inner
        self.grammar_kind = grammar_kind
        self.grammar_schema = grammar_schema
        self.grammar_schema_json = grammar_schema_json
        self.grammar_strict = grammar_strict
        self.grammar_gid = grammar_gid

    @property
    def repair_escapes(self) -> bool:
        return bool(getattr(self.inner, "repair_escapes", False))

    def iter_errors(self, value):
        return self.inner.iter_errors(value)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class _Repairing:
    """A validator that also tells validated_json to retry once, after a strict parse failed, with the backslashes that
    are not valid JSON escapes doubled (response_format "repair_latex_escapes": true, #2893)."""
    repair_escapes = True

    def __init__(self, inner):
        self.inner = inner

    def iter_errors(self, value):
        return self.inner.iter_errors(value)

    def __getattr__(self, name):
        return getattr(self.inner, name)


_HEX = "0123456789abcdefABCDEF"


def repair_latex_escapes(text: str) -> str:
    r"""Double every backslash that does not start a valid JSON escape, so \alpha and \gamma read as text.
    The valid escapes (\b \f \n \r \t \/ \" and a well-formed \uXXXX) stay as they are: a model cannot be told
    from LaTeX there, so a \beta next to a \alpha comes back with a backspace. Pairs of backslashes are skipped."""
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        nxt = text[i + 1] if i + 1 < n else ""
        if nxt in ("\\", '"', "/", "b", "f", "n", "r", "t"):
            out.append(ch + nxt)
            i += 2
        elif nxt == "u" and len(text) >= i + 6 and all(c in _HEX for c in text[i + 2:i + 6]):
            out.append(text[i:i + 6])
            i += 6
        else:
            out.append("\\\\")
            i += 1
    return "".join(out)


_jsonschema = None                     # (validators, SchemaError, Registry, NoSuchResource), False when not installed
_jsonschema_lock = threading.Lock()


def jsonschema_modules():
    """jsonschema, imported on first use; None when it is not installed (said once, in the server window)."""
    global _jsonschema
    with _jsonschema_lock:
        if _jsonschema is None:
            try:
                from jsonschema import validators
                from jsonschema.exceptions import SchemaError
                from referencing import Registry
                from referencing.exceptions import NoSuchResource
                _jsonschema = (validators, SchemaError, Registry, NoSuchResource)
            except ImportError:
                _jsonschema = False
                print('[strata] response_format json_schema: the Python package jsonschema is not installed, so '
                      'answers are only checked to be one JSON object (python -m pip install "jsonschema>=4.23,<5")',
                      flush=True)
        return _jsonschema or None


def _only_objects(node, root, refs=()):
    """True when every value `node` accepts is a JSON object, so "return one JSON object" stays true.

    `type: object`, an anyOf/oneOf whose branches all qualify (e.g. a root union of object shapes, which llama.cpp's
    grammar path accepts and apps send), an allOf with a qualifying member, or a local `$ref` to one of these.
    Anything that can also be an array, string, number, boolean or null (including `type: ["object", "null"]`) is
    not, and a `$ref` cycle never qualifies.
    """
    if not isinstance(node, dict):
        return False
    if node.get("type") == "object":
        return True
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#") and ref not in refs:
        target = root
        for part in ref[1:].split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                return False
            target = target[part]
        return _only_objects(target, root, refs + (ref,))
    for key in ("anyOf", "oneOf"):
        branches = node.get(key)
        if isinstance(branches, list) and branches and all(_only_objects(b, root, refs) for b in branches):
            return True
    branches = node.get("allOf")
    return isinstance(branches, list) and any(_only_objects(b, root, refs) for b in branches)


def prepare_format(response_format, messages, with_tools=False):
    if response_format is None:
        return messages, None
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be an object")
    kind = response_format.get("type")
    if kind == "text":
        return messages, None
    if kind == "json_object":
        schema = {"type": "object"}
        strict = False
        modules = None                 # the standard library is enough for "one JSON object"
    elif kind == "json_schema":
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
            raise ValueError("response_format.json_schema needs a schema object")
        if not isinstance(spec.get("name"), str) or not spec["name"]:
            raise ValueError("response_format.json_schema needs a name")
        if "strict" in spec and not isinstance(spec["strict"], bool):
            raise ValueError("response_format.json_schema.strict must be boolean")
        schema = spec["schema"]
        strict = bool(spec.get("strict", False))
        if not _only_objects(schema, schema):
            raise ValueError("response_format schema must accept only JSON objects at its root "
                             "(type object, or anyOf/oneOf of object schemas)")
        modules = jsonschema_modules()
    else:
        raise ValueError("response_format.type must be text, json_object or json_schema")

    def check_refs(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("$ref", "$dynamicRef") and isinstance(value, str) and not value.startswith("#"):
                    raise ValueError("response_format supports only local schema references (#...)")
                check_refs(value)
        elif isinstance(node, list):
            for value in node:
                check_refs(value)
    check_refs(schema)
    if modules is None:
        validator = _ObjectOnly()
    else:
        validators, SchemaError, Registry, NoSuchResource = modules

        def no_remote(uri):
            raise NoSuchResource(ref=uri)

        try:
            cls = validators.validator_for(schema)
            cls.check_schema(schema)
            validator = cls(schema, registry=Registry(retrieve=no_remote))
        except SchemaError as exc:
            raise ValueError(f"invalid response_format schema: {exc.message}") from exc
    schema_json = json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    grammar_gid = hashlib.sha256(f"{kind}:{int(strict)}:{schema_json}".encode("utf-8")).hexdigest()[:16]
    validator = _FormatValidator(
        validator,
        grammar_kind=kind,
        grammar_schema=schema,
        grammar_schema_json=schema_json,
        grammar_strict=strict,
        grammar_gid=grammar_gid,
    )
    directive = ("OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. "
                 "No Markdown, headings, code fences, commentary, or text outside the JSON. "
                 "Use every required field, correct types, and only allowed fields. "
                 "Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n" +
                 schema_json)
    if with_tools:
        # /v1/responses (#782): the schema is for the final answer; a turn that calls a tool is not an answer
        directive += ("\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is "
                      "what you write once you are done with the tools.")
    if response_format.get("repair_latex_escapes") is True:
        validator = _Repairing(validator)
    messages = [dict(message) for message in messages]
    if messages and messages[0].get("role") == "system":
        content = messages[0].get("content") or ""
        if isinstance(content, list):
            messages[0]["content"] = content + [{"type": "text", "text": directive}]
        else:
            messages[0]["content"] = content + "\n\n" + directive
    else:
        messages.insert(0, {"role": "system", "content": directive})
    return messages, validator


def extract_json(text: str) -> str:
    """The first JSON object in `text`: a ```-fenced block's inside when there is one, else the text
    from its first `{`.  Empty when there is nothing to take.  The server's json_schema logprobs
    alignment reads the model's own JSON form with it."""
    s = (text or "").strip()
    if not s:
        return ""
    if s.startswith("```"):
        first = s.find("\n")
        if first != -1:
            end = s.find("```", first + 1)
            if end != -1:
                s = s[first + 1:end].strip()
    start = s.find("{")
    if start == -1:
        return s
    for i, ch in enumerate(s[:start]):
        if ch != "[":
            continue
        if not s[i + 1:start].replace("[", "").strip():
            return s[i:]
        try:
            value, end = json.JSONDecoder().raw_decode(s, i)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, list) and end > start:
            return s[i:end]
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "\"":
                in_str = False
        else:
            if ch == "\"":
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[start:i + 1]
    return s[start:]


def validated_json(text, validator, finish):
    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key}")
            obj[key] = value
        return obj

    def constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    if finish != "stop":
        raise StructuredOutputError(f"structured output was incomplete (finish_reason={finish}); increase the output budget")
    try:
        value = json.loads(extract_json(text), object_pairs_hook=pairs, parse_constant=constant)
        canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError) as exc:
        value = None
        if getattr(validator, "repair_escapes", False):      # opt-in (#2893); only after the strict parse failed
            try:
                value = json.loads(repair_latex_escapes(extract_json(text)), object_pairs_hook=pairs,
                                   parse_constant=constant)
                canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                print("[strata] structured output: repaired backslashes that were not valid JSON escapes", flush=True)
            except (ValueError, TypeError):
                value = None
        if value is None:
            raise StructuredOutputError(f"model did not return valid JSON: {exc}") from exc
    try:
        error = next(validator.iter_errors(value), None)
    except Exception as exc:
        raise StructuredOutputError(f"could not validate structured output: {exc}") from exc
    if error is not None:
        path = "/" + "/".join(str(part) for part in error.absolute_path)
        raise StructuredOutputError(f"model output failed the JSON Schema at {path}: {error.message}")
    return canonical


_STRIP_TOOL_SCHEMA_KEYS = frozenset({
    "minLength", "maxLength", "format", "pattern",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minItems", "maxItems", "uniqueItems",
    "minProperties", "maxProperties",
    "description", "title", "default", "examples",
    "$schema", "$id", "$comment", "readOnly", "writeOnly", "deprecated",
})
_SCHEMA_MAP_KEYS = frozenset({"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"})
_SCHEMA_LIST_KEYS = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})
_SCHEMA_SINGLE_KEYS = frozenset({
    "items", "additionalProperties", "additionalItems", "not", "if", "then", "else", "contains", "propertyNames",
})
_TOOL_WS_FORMAT = {"type": "regex", "pattern": "[ \\t\\r\\n]{0,8}"}


class _UnsupportedToolSchema(Exception):
    pass


def _sanitize_tool_param_schema(node):
    """Deep-copy a tool parameter JSON Schema node, stripping keywords that cause XGrammar's
    XMLToolCallingConverter to blow up compilation or lose `</parameter>` exclusion, and rejecting
    remote `$ref` / `$dynamicRef` references."""
    if not isinstance(node, dict):
        return copy.deepcopy(node)
    out = {}
    for key, value in node.items():
        if key in ("$ref", "$dynamicRef") and isinstance(value, str) and not value.startswith("#"):
            raise _UnsupportedToolSchema("remote schema reference")
        if key in _STRIP_TOOL_SCHEMA_KEYS:
            continue
        if key in _SCHEMA_MAP_KEYS and isinstance(value, dict):
            out[key] = {
                prop_name: _sanitize_tool_param_schema(prop_schema)
                for prop_name, prop_schema in value.items()
            }
        elif key in _SCHEMA_LIST_KEYS and isinstance(value, list):
            out[key] = [_sanitize_tool_param_schema(item) for item in value]
        elif key in _SCHEMA_SINGLE_KEYS:
            if isinstance(value, dict):
                out[key] = _sanitize_tool_param_schema(value)
            elif isinstance(value, list):
                out[key] = [_sanitize_tool_param_schema(item) for item in value]
            else:
                out[key] = copy.deepcopy(value)
        elif key in ("enum", "const"):
            out[key] = copy.deepcopy(value)
        elif isinstance(value, dict):
            out[key] = _sanitize_tool_param_schema(value)
        elif isinstance(value, list):
            out[key] = [
                _sanitize_tool_param_schema(item) if isinstance(item, dict) else copy.deepcopy(item)
                for item in value
            ]
        else:
            out[key] = copy.deepcopy(value)
    return out


def build_qwen_tool_call_structural_tag(tools) -> tuple[str, str] | None:
    """Build an XGrammar `structural_tag` JSON payload constraining the body inside `<tool_call>...</tool_call>`
    for Qwen XML tool calls (`<function=NAME>...</function>` with `qwen_xml_parameter`).

    Returns `(gid, payload_json)` with deterministic SHA-256 prefix `gid`, or `None` if `tools` is empty
    or contains an invalid tool name / unsupported remote schema reference.
    """
    if not isinstance(tools, list) or not tools:
        return None
    seen_names: set[str] = set()
    tool_tags: list[dict] = []
    for tool in tools:
        if not isinstance(tool, dict):
            return None
        name = tool.get("name")
        if not isinstance(name, str) or not name or any(ch in name for ch in "<>\r\n"):
            return None
        if name in seen_names:
            continue
        seen_names.add(name)
        raw_params = tool.get("parameters")
        if raw_params is None and "input_schema" in tool:
            raw_params = tool.get("input_schema")
        if raw_params is None or raw_params == {}:
            content_format = dict(_TOOL_WS_FORMAT)
        else:
            if not isinstance(raw_params, dict):
                return None
            try:
                params = _sanitize_tool_param_schema(raw_params)
            except _UnsupportedToolSchema:
                return None
            if "properties" in params and "type" not in params:
                params["type"] = "object"
            if (params.get("type") == "object"
                    and not any(k in params for k in ("anyOf", "oneOf", "allOf", "patternProperties"))):
                props = params.get("properties")
                if isinstance(props, dict) and len(props) > 0:
                    if "additionalProperties" not in params:
                        params["additionalProperties"] = False
                    req_keys = params.get("required")
                    if isinstance(req_keys, list):
                        params["required"] = [k for k in req_keys if isinstance(k, str) and k in props]
                    content_format = {
                        "type": "qwen_xml_parameter",
                        "json_schema": params,
                        "any_order": True,
                        "max_whitespace_cnt": 16,
                    }
                elif (not props) and params.get("additionalProperties") in (None, False):
                    content_format = dict(_TOOL_WS_FORMAT)
                else:
                    content_format = {
                        "type": "qwen_xml_parameter",
                        "json_schema": params,
                        "any_order": True,
                        "max_whitespace_cnt": 16,
                    }
            else:
                content_format = {
                    "type": "qwen_xml_parameter",
                    "json_schema": params,
                    "any_order": True,
                    "max_whitespace_cnt": 16,
                }
        tool_tags.append({
            "type": "tag",
            "begin": f"<function={name}>",
            "content": content_format,
            "end": "</function>",
        })
    if not tool_tags:
        return None
    body = tool_tags[0] if len(tool_tags) == 1 else {"type": "or", "elements": tool_tags}
    doc = {
        "type": "structural_tag",
        "format": {
            "type": "sequence",
            "elements": [
                dict(_TOOL_WS_FORMAT),
                body,
                dict(_TOOL_WS_FORMAT),
            ],
        },
    }
    try:
        payload = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)
    except (TypeError, ValueError):
        return None
    gid = hashlib.sha256(f"structural_tag:0:{payload}".encode("utf-8")).hexdigest()[:16]
    return gid, payload
