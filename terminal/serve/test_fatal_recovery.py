"""Real pipe/process protocol regression for a native ERR that leaves its process alive."""
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import json
import urllib.error
import urllib.request
from serve.server import StrataEngine, Service, ChatTemplate, EngineDied, serve
from serve.test_server import ByteTokenizer

FAKE=r'''
import sys
from pathlib import Path
state=Path(sys.argv[sys.argv.index('--state')+1])
mode=sys.argv[sys.argv.index('--mode')+1]
limit=int(sys.argv[sys.argv.index('--fail-count')+1]) if '--fail-count' in sys.argv else 1
batch=int(sys.argv[sys.argv.index('--batch')+1]) if '--batch' in sys.argv else 0
if batch:print(f'INFO batch_slots={batch}',flush=True)
if '--vram-elastic' in sys.argv:print('INFO vram_elastic=1',flush=True)
print('READY 4096 stop',flush=True)
for line in sys.stdin:
 if line.startswith('QUIT'):break
 if line.startswith('VRAM'):
  count=int(state.read_text()) if state.exists() else 0
  if mode=='vram_fatal_exit3' and count<limit:
   state.write_text(str(count+1))
   print('ERR fatal GPU error: VRAM: command buffer failed',flush=True)
   sys.exit(3)
  print('VRAM expert_slots=4 expert_cache_mib=16 expert_cache_full_mib=16 vram_free_mib=1024',flush=True)
  continue
 if line.startswith(('GEN','BGEN')):
  count=int(state.read_text()) if state.exists() else 0
  if count<limit:
   state.write_text(str(count+1))
   if mode=='invalid':print('ERR prompt exceeds context',flush=True)
   elif mode=='oom':print('ERR eval: out of memory',flush=True)
   elif mode=='old_cb_failed':print('ERR eval: command buffer failed',flush=True)
   elif mode=='old_ima':print('ERR eval: an illegal memory access was encountered',flush=True)
   elif mode=='new_cb_exit3':
    print('ERR fatal GPU error: eval: command buffer failed',flush=True)
    sys.exit(3)
   elif mode=='expired':print("ERR verify: the GPU stopped waiting for the CPU experts' rows (flag M) of layer 17 (group 0, window 3 at position 4100, 1 tokens, device 0 layers [0,48)): the CPU took 412 ms, longer than the GPU's wait of 200 reads; the window was discarded",flush=True);print('DONE 0 1 0 1 error',flush=True)
   else:
    kind='verify batch' if mode=='batch' else 'verify'
    print(f'ERR {kind}: timed out at layer 18; its GPU waits were released and the GPU finished (#267)',flush=True)
    print('DONE 0 1 0 1 error',flush=True)
   continue
  if line.startswith('BGEN '):
   parts=line.split()
   slot=int(parts[1]);mn=int(parts[2])
   if mn<=1:print(f'T 90\nDONE 1 1 0 1 length\nBADM {slot} 0',flush=True)
   else:print(f'T 90\nDONE 1 1 0 1 length\nBADM {slot} 1\nBT {slot} 90\nBDONE {slot} 2 stop 1.0',flush=True)
  else:
   print('T 90\nDONE 1 1 0 1 stop',flush=True)
'''

class FatalRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);py=self.root/'native.py'
        if os.name=='nt':   # no shebangs on Windows: a .cmd runs the same fake engine
            py.write_text(FAKE);self.script=self.root/'native.cmd'
            self.script.write_text(f'@"{sys.executable}" "{py}" %*\r\n')
        else:
            self.script=py;py.write_text('#!'+sys.executable+'\n'+FAKE);py.chmod(0o700)
    def engine(self,mode='fatal',fail_count=1,batch=0,vram_elastic=False):
        args=['--state',str(self.root/'state'),'--mode',mode]
        if fail_count!=1:args+=['--fail-count',str(fail_count)]
        if batch:args+=['--batch',str(batch)]
        if vram_elastic:args+=['--vram-elastic']
        e=StrataEngine(str(self.script),args)
        self.addCleanup(e.close);return e
    def service(self,e):
        return Service(e,ByteTokenizer(),ChatTemplate(Path(__file__).parent/'chat_template.jinja'))
    def wait_dead(self,e):
        end=time.monotonic()+2
        while e.alive() and time.monotonic()<end:time.sleep(.01)
        self.assertFalse(e.alive(),'unrecoverable native ERR must invalidate health before a new request')
    def run_request(self,svc):
        return list(svc.run([1],False,[],8,{},threading.Event()))
    def test_fatal_error_is_not_a_success_and_next_request_reloads(self):
        e=self.engine();svc=self.service(e)
        with self.assertRaises(EngineDied):self.run_request(svc)
        self.wait_dead(e)
        self.assertIs(svc.engine,e,'the failed request must not be retried automatically')
        self.assertEqual(svc.history[-1]['finish'],'error')
        result=self.run_request(svc);self.addCleanup(svc.engine.close)
        self.assertTrue(svc.engine.alive())
        self.assertTrue(svc.loaded());self.assertEqual(result[-1][1]['completion_tokens'],1)
    def test_http_health_and_next_request_recovery(self):
        old=self.engine();svc=self.service(old);http=serve(svc,port=0)
        base=f'http://127.0.0.1:{http.server_address[1]}'
        body={'messages':[{'role':'user','content':'hi'}],'max_tokens':8,
              'chat_template_kwargs':{'enable_thinking':False},'stream':True}
        try:
            def post():
                req=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=5) as r:return r.read().decode()
            text=post()
            self.assertIn('"error"',text);self.assertTrue(text.rstrip().endswith('data: [DONE]'))
            with urllib.request.urlopen(base+'/health',timeout=5) as r:self.assertFalse(json.load(r)['loaded'])
            body['stream']=False
            self.assertEqual(json.loads(post())['usage']['completion_tokens'],1)
            with urllib.request.urlopen(base+'/health',timeout=5) as r:self.assertTrue(json.load(r)['loaded'])
        finally:
            http.shutdown();http.server_close();svc.engine.close()
    def test_batch_timeout_signature_also_invalidates_engine(self):
        e=self.engine('batch')
        with self.assertRaises(EngineDied):list(e.generate([1],8,{},threading.Event()))
        self.wait_dead(e)

    def feed(self,e,lines,slots):
        import queue
        class P:
            stdout=iter(lines)
            terminated=False
            def terminate(self):self.terminated=True
        old=e.proc;e.proc=P();e.lines=queue.Queue();e.slot_q=[queue.Queue() for _ in range(slots)];e.ended=False
        e._pump()
        self.assertTrue(e.ended);self.assertTrue(e.proc.terminated)
        self.assertIsNone(e.lines.get_nowait());self.assertTrue(e.lines.empty())   # EOF, never the trailing DONE
        e.proc=old
    def test_fatal_lines_are_checked_before_batch_routing(self):
        e=self.engine('fatal')
        self.feed(e,['ERR verify batch: timed out at layer 3\n','BDONE 0 1 0 1 error\n'],2)
        self.assertTrue(all(q.get_nowait() is None and q.empty() for q in e.slot_q))   # only the EOF reached a slot, not the BDONE
    def test_an_earlier_window_never_finished_is_fatal(self):
        e=self.engine('fatal')
        self.feed(e,['ERR verify: an earlier window never finished on the GPU (#267); restart the engine\n','DONE 0 1 0 1 error\n'],0)
        self.feed(e,['ERR verify batch: an earlier window never finished on the GPU (#267)\n'],2)
    # #5160: the Intel engine's window whose GPU wait on the host ran out (window_wait.hpp) is fatal like #267
    def test_wait_expired_is_fatal_and_next_request_reloads(self):
        e=self.engine('expired');svc=self.service(e)
        with self.assertRaises(EngineDied):self.run_request(svc)
        self.wait_dead(e)
        self.assertEqual(svc.history[-1]['finish'],'error')
        result=self.run_request(svc);self.addCleanup(svc.engine.close)
        self.assertTrue(svc.engine.alive());self.assertEqual(result[-1][1]['completion_tokens'],1)
    def test_wait_expired_line_is_checked_before_batch_routing(self):
        e=self.engine('expired')
        self.feed(e,["ERR verify: the GPU stopped waiting for the CPU experts' rows (flag M) of layer 17 (group 0, window 3 at position 4100, 1 tokens, device 0 layers [0,48)): the CPU took 412 ms, longer than the GPU's wait of 200 reads; the window was discarded\n",'BDONE 0 1 0 1 error\n'],2)
        self.assertTrue(all(q.get_nowait() is None and q.empty() for q in e.slot_q))
    def test_wait_expired_http_is_the_503_restart(self):
        old=self.engine('expired');svc=self.service(old);http=serve(svc,port=0)
        base=f'http://127.0.0.1:{http.server_address[1]}'
        body={'messages':[{'role':'user','content':'hi'}],'max_tokens':8,
              'chat_template_kwargs':{'enable_thinking':False},'stream':False}
        def post():
            req=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=5) as r:return r.status,json.loads(r.read().decode())
        try:
            with self.assertRaises(urllib.error.HTTPError) as cm:post()
            self.assertEqual(cm.exception.code,503)
            self.assertIn('the next request restarts it',cm.exception.read().decode())
            status,reply=post()
            self.assertEqual(status,200);self.assertEqual(reply['usage']['completion_tokens'],1)
        finally:
            http.shutdown();http.server_close();svc.engine.close()
    def test_generate_batched_refuses_a_dead_engine(self):
        e=self.engine('fatal');e.close()
        with self.assertRaises(EngineDied):list(e.generate_batched([1],8,{},threading.Event()))

    def test_validation_error_does_not_kill_engine(self):
        e=self.engine('invalid')
        pid0=e.proc.pid
        with self.assertRaises(ValueError):list(e.generate([1],8,{},threading.Event()))
        self.assertTrue(e.alive())
        self.assertEqual(e.proc.pid,pid0)
        self.assertEqual(list(e.generate([1],8,{},threading.Event())),[90])
    def test_oom_error_does_not_kill_engine_and_returns_400(self):
        e=self.engine('oom');pid0=e.proc.pid;svc=self.service(e);http=serve(svc,port=0)
        base=f'http://127.0.0.1:{http.server_address[1]}'
        body={'messages':[{'role':'user','content':'hi'}],'max_tokens':8,
              'chat_template_kwargs':{'enable_thinking':False},'stream':False}
        def post():
            req=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=5) as r:return r.status,json.loads(r.read().decode())
        try:
            with self.assertRaises(urllib.error.HTTPError) as cm:post()
            self.assertEqual(cm.exception.code,400)
            self.assertIn('out of memory',cm.exception.read().decode())
            self.assertTrue(e.alive());self.assertEqual(e.proc.pid,pid0)
            with urllib.request.urlopen(base+'/health',timeout=5) as r:self.assertTrue(json.load(r)['loaded'])
            status,reply=post()
            self.assertEqual(status,200);self.assertEqual(reply['usage']['completion_tokens'],1)
            self.assertEqual(e.proc.pid,pid0)
        finally:
            http.shutdown();http.server_close();svc.engine.close()
    def _assert_fatal_gpu_http_recovery(self,mode,expected_phrase):
        old=self.engine(mode);svc=self.service(old);http=serve(svc,port=0)
        base=f'http://127.0.0.1:{http.server_address[1]}'
        body={'messages':[{'role':'user','content':'hi'}],'max_tokens':8,
              'chat_template_kwargs':{'enable_thinking':False},'stream':False}
        def post():
            req=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=5) as r:return r.status,json.loads(r.read().decode())
        try:
            with self.assertRaises(urllib.error.HTTPError) as cm:post()
            self.assertEqual(cm.exception.code,503)
            err_body=cm.exception.read().decode()
            self.assertIn(expected_phrase,err_body)
            self.assertIn('the next request restarts it',err_body)
            self.wait_dead(old)
            self.assertTrue((old.last_err or '').startswith('fatal GPU error'))
            with urllib.request.urlopen(base+'/health',timeout=5) as r:self.assertFalse(json.load(r)['loaded'])
            status,reply=post()
            self.assertEqual(status,200);self.assertEqual(reply['usage']['completion_tokens'],1)
            self.assertEqual(len(svc._fatal_gpu_times),1)
            with urllib.request.urlopen(base+'/health',timeout=5) as r:self.assertTrue(json.load(r)['loaded'])
        finally:
            http.shutdown();http.server_close();svc.engine.close()
    def test_old_engine_command_buffer_failed_recovers_and_restarts(self):
        self._assert_fatal_gpu_http_recovery('old_cb_failed','command buffer failed')
    def test_old_engine_illegal_memory_access_recovers_and_restarts(self):
        self._assert_fatal_gpu_http_recovery('old_ima','illegal memory access')
    def test_new_engine_fatal_gpu_error_exit3_recovers_and_restarts(self):
        self._assert_fatal_gpu_http_recovery('new_cb_exit3','command buffer failed')
    def _assert_three_fatal_gpu_deaths_trip_circuit_breaker(self,mode):
        e=self.engine(mode,fail_count=5);svc=self.service(e)
        for expected_deaths in (1,2,3):
            with self.assertRaises(EngineDied):self.run_request(svc)
            self.wait_dead(e)
            if expected_deaths<3:
                # Next request restarts cleanly, then hits the next fatal death
                continue
        # 4th request sees the 3rd death and trips the 3-in-10-minutes circuit breaker without restarting
        with self.assertRaises(EngineDied) as cm:self.run_request(svc)
        self.assertIn('3 times in 10 minutes',str(cm.exception))
        self.assertIn('not started again',str(cm.exception))
        self.assertFalse(e.alive())
        self.assertEqual(int((self.root/'state').read_text()),3)
    def test_old_engine_command_buffer_failed_trips_circuit_breaker(self):
        self._assert_three_fatal_gpu_deaths_trip_circuit_breaker('old_cb_failed')
    def test_new_engine_fatal_gpu_exit3_trips_circuit_breaker(self):
        self._assert_three_fatal_gpu_deaths_trip_circuit_breaker('new_cb_exit3')
    def _assert_batch_fatal_gpu_http_recovery(self,mode,expected_phrase,max_tokens):
        old=self.engine(mode,batch=2);self.assertEqual(old.batch,2)
        svc=self.service(old);http=serve(svc,port=0)
        base=f'http://127.0.0.1:{http.server_address[1]}'
        body={'messages':[{'role':'user','content':'hi'}],'max_tokens':max_tokens,
              'chat_template_kwargs':{'enable_thinking':False},'stream':False}
        def post():
            req=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=5) as r:return r.status,json.loads(r.read().decode())
        try:
            with self.assertRaises(urllib.error.HTTPError) as cm:post()
            self.assertEqual(cm.exception.code,503)
            err_body=cm.exception.read().decode()
            self.assertIn(expected_phrase,err_body)
            self.assertIn('the next request restarts it',err_body)
            self.wait_dead(old)
            self.assertTrue((old.last_err or '').startswith('fatal GPU error'))
            with urllib.request.urlopen(base+'/health',timeout=5) as r:self.assertFalse(json.load(r)['loaded'])
            status,reply=post()
            self.assertEqual(status,200);self.assertEqual(reply['usage']['completion_tokens'],1)
            self.assertEqual(svc.engine.batch,2)
            self.assertEqual(len(svc._fatal_gpu_times),1)
            with urllib.request.urlopen(base+'/health',timeout=5) as r:self.assertTrue(json.load(r)['loaded'])
        finally:
            http.shutdown();http.server_close();svc.engine.close()
    def test_batch_old_engine_command_buffer_failed_bgen_recovers_and_restarts(self):
        self._assert_batch_fatal_gpu_http_recovery('old_cb_failed','command buffer failed',max_tokens=1)
    def test_batch_new_engine_fatal_gpu_exit3_bgen_recovers_and_restarts(self):
        self._assert_batch_fatal_gpu_http_recovery('new_cb_exit3','command buffer failed',max_tokens=1)
    def test_batch_old_engine_command_buffer_failed_solo_recovers_and_restarts(self):
        self._assert_batch_fatal_gpu_http_recovery('old_cb_failed','command buffer failed',max_tokens=8)
    def test_batch_new_engine_fatal_gpu_exit3_solo_recovers_and_restarts(self):
        self._assert_batch_fatal_gpu_http_recovery('new_cb_exit3','command buffer failed',max_tokens=8)
    def test_old_fatal_gpu_line_is_checked_before_batch_routing(self):
        e=self.engine('old_cb_failed')
        self.feed(e,['ERR eval: command buffer failed\n','BDONE 0 1 0 1 error\n'],2)
        self.assertEqual(e.last_err,'fatal GPU error: eval: command buffer failed')
        self.assertTrue(all(q.get_nowait() is None and q.empty() for q in e.slot_q))
    def test_vram_fatal_gpu_error_returns_503_and_next_request_restarts(self):
        old=self.engine('vram_fatal_exit3',vram_elastic=True);svc=self.service(old);http=serve(svc,port=0)
        base=f'http://127.0.0.1:{http.server_address[1]}'
        chat_body={'messages':[{'role':'user','content':'hi'}],'max_tokens':8,
                   'chat_template_kwargs':{'enable_thinking':False},'stream':False}
        try:
            vreq=urllib.request.Request(base+'/v1/vram',data=json.dumps({'reserve_mib':1024}).encode(),
                                        headers={'Content-Type':'application/json'})
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(vreq,timeout=5)
            self.assertEqual(cm.exception.code,503)
            self.assertIn('command buffer failed',cm.exception.read().decode())
            self.wait_dead(old)
            self.assertTrue((old.last_err or '').startswith('fatal GPU error'))
            with urllib.request.urlopen(base+'/health',timeout=5) as r:self.assertFalse(json.load(r)['loaded'])
            creq=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(chat_body).encode(),
                                        headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(creq,timeout=5) as r:
                self.assertEqual(r.status,200)
                self.assertEqual(json.loads(r.read().decode())['usage']['completion_tokens'],1)
            self.assertEqual(len(svc._fatal_gpu_times),1)
            with urllib.request.urlopen(base+'/health',timeout=5) as r:self.assertTrue(json.load(r)['loaded'])
        finally:
            http.shutdown();http.server_close();svc.engine.close()
    def test_closed_serial_engine_rejects_without_accessing_closed_pipe(self):
        e=self.engine();e.close()
        with self.assertRaises(EngineDied):list(e.generate([1],8,{},threading.Event()))
if __name__=='__main__':unittest.main()
