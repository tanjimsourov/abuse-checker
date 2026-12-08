import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

from batch_transfer import BatchStore, BatchError


class BatchStoreTests(unittest.TestCase):
    def test_two_batches_allowed_and_only_acknowledged_uploads_are_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            original = base/'original.mp4'; original.write_bytes(b'one')
            state = base/'state'
            store = BatchStore(state, max_bytes=1000, reserve=0)
            sample = {'path':'a/f.mp4','bytes':3,
                      'sha256':hashlib.sha256(b'one').hexdigest()}
            a,b,c = (x*32 for x in 'abc')
            self.assertEqual(store.declare(a,[sample])['missing'],[0])
            store.put(a,0,BytesIO(b'one'),3)
            self.assertEqual(store.declare(a,[sample])['missing'],[])
            store.declare(b,[sample]); store.put(b,0,BytesIO(b'one'),3)
            with self.assertRaises(BatchError):
                store.declare(c,[sample])
            job = {'status':'complete','report_sha256':'f'*64,'reports_available':True}
            with self.assertRaises(BatchError):
                store.release(a,'0'*64,job)
            self.assertTrue((store.videos(a)/'a/f.mp4').is_file())
            self.assertTrue(store.release(a,'f'*64,job)['released'])
            self.assertTrue(store.release(a,'f'*64,job)['released'])
            self.assertFalse(store.videos(a).exists())
            self.assertTrue(store.videos(b).exists())
            self.assertEqual(original.read_bytes(),b'one')
            store.declare(c,[sample])

    def test_incomplete_or_bad_checksum_never_becomes_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = BatchStore(Path(tmp), max_bytes=1000, reserve=0)
            record = {'path':'clip.mp4','bytes':3,'sha256':hashlib.sha256(b'abc').hexdigest()}
            a='a'*32
            s.declare(a,[record])
            for body in (b'a',b'bad'):
                with self.assertRaises(BatchError):
                    s.put(a,0,BytesIO(body),3)
                self.assertEqual(s.declare(a,[record])['missing'],[0])
            s.put(a,0,BytesIO(b'abc'),3)
            self.assertTrue(s.info(a)['ready'])

    def test_pipeline_prefetches_while_scanning_then_saves_and_releases_every_batch(self):
        import json
        import threading
        import time
        from report_api import Jobs, REPORT_FILES, build_server
        from download_reports import Client
        from run_uploaded_batches import open_plan, run_batches

        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir()
            for i in range(203):
                (source/f'{i:03}.MP4').write_bytes(str(i).encode())
            out=root/'caller';out.mkdir()
            store=BatchStore(root/'staging',max_bytes=10000,reserve=0)
            plan_path=out/'batch-plan.json'
            token='fixture-test-token-'+('x'*31)
            started=[]; observed_overlap=[]

            def factory(batch_id):
                reports=root/'scanner'/batch_id
                def scan(limit,log,stop):
                    videos=store.videos(batch_id)
                    paths=list(videos.rglob('*.MP4'))
                    started.append(len(paths))
                    if batch_id==plan['batches'][0]['id']:
                        following=plan['batches'][1]['id']
                        until=time.monotonic()+10
                        while time.monotonic()<until:
                            try:
                                if store.info(following)['ready']:
                                    observed_overlap.append(True);break
                            except BatchError:
                                pass
                            time.sleep(.01)
                        if not observed_overlap:
                            return 1
                    reports.mkdir(parents=True)
                    for name in REPORT_FILES:
                        (reports/name).write_text(json.dumps(sorted(p.name for p in paths)))
                    return 0
                return reports,scan

            jobs=Jobs(root/'jobs',None,None,factory=factory)
            server=build_server(0,token,jobs,batches=store)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                client=Client(f'http://127.0.0.1:{server.server_port}',token,allow_loopback_http=True)
                plan=open_plan(plan_path,source,client.base,100)
                self.assertEqual(client.health()['mode'],'upload')
                self.assertEqual(run_batches(client,source,out,plan,plan_path,interval=.02),0)
                self.assertEqual(started,[100,100,3]);self.assertTrue(observed_overlap)
                for batch in plan['batches']:
                    job=batch['id']
                    self.assertTrue(store.info(job)['released'])
                    self.assertGreaterEqual(plan['timing'][job]['gpu_job_seconds'],0)
                    self.assertGreater(plan['timing'][job]['uploaded_bytes'],0)
                    self.assertFalse(store.videos(job).exists())
                    self.assertEqual(sorted(p.name for p in (out/job).iterdir()),sorted(REPORT_FILES))
                self.assertEqual(len(list(source.glob('*.MP4'))),203)
                self.assertEqual((source/'202.MP4').read_bytes(),b'202')
                self.assertEqual(run_batches(client,source,out,plan,plan_path,interval=.02),0)
                self.assertEqual(started,[100,100,3])
            finally:
                server.shutdown();server.server_close();jobs.close();thread.join(2)

    def test_ack_does_not_wait_for_streaming_the_next_video(self):
        import threading
        with tempfile.TemporaryDirectory() as tmp:
            s=BatchStore(Path(tmp),max_bytes=1000,reserve=0)
            rec={'path':'v.mp4','bytes':3,'sha256':hashlib.sha256(b'new').hexdigest()}
            a,b='a'*32,'b'*32
            s.declare(a,[rec]); s.put(a,0,BytesIO(b'new'),3); s.declare(b,[rec])
            entered=threading.Event()
            finish=threading.Event()
            released=threading.Event()
            class Slow:
                def read(self,size):
                    entered.set();finish.wait(3)
                    return b'new'
            uploading=threading.Thread(target=s.put,args=(b,0,Slow(),3))
            uploading.start()
            try:
                self.assertTrue(entered.wait(1))
                def ack():
                    s.release(a,'f'*64,{'status':'complete','report_sha256':'f'*64,
                                        'reports_available':True})
                    released.set()
                ack_thread=threading.Thread(target=ack);ack_thread.start()
                try:
                    self.assertTrue(released.wait(.8))
                    self.assertTrue(uploading.is_alive())
                finally:
                    finish.set();ack_thread.join(2)
            finally:
                finish.set();uploading.join(2)

    def test_uploaded_source_paths_in_report_use_caller_relative_names(self):
        import json
        from catalog import connect, export, init_master, inventory, set_setting
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'staging'/'videos'
            media=source/'folder'/'Example.mp4'
            media.parent.mkdir(parents=True);media.write_bytes(b'fixture')
            out=root/'reports'
            with connect(out/'progress.sqlite3') as c:
                init_master(c);inventory(c,source,[media])
                set_setting(c,'report_relative_sources','yes')
                export(c,out,None,'fixture')
            data=json.loads((out/'unified_review.json').read_text())
            self.assertEqual(data[0]['source'],'folder/Example.mp4')
            self.assertNotIn(str(root),(out/'unified_review.csv').read_text(encoding='utf-8-sig'))
