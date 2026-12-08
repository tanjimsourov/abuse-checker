import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import uuid

from report_api import Jobs, build_server, REPORT_FILES
from download_reports import Client, download_job

TOKEN = 'fixture-token-do-not-use0123456789'


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.work = self.root/'work'
        self.work.mkdir()
        self.code = 0
        self.emit = True
        self.allow = threading.Event()
        self.allow.set()
        self.calls = []

        def run(limit, log, stop):
            self.calls.append(limit)
            self.allow.wait(4)
            if self.emit:
                for name in REPORT_FILES:
                    (self.work/name).write_bytes(b'fixture report')
            return self.code

        self.jobs = Jobs(self.root/'jobs', self.work, run)
        self.server = build_server(0, TOKEN, self.jobs)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f'http://127.0.0.1:{self.server.server_port}'
        self.client = Client(self.base, TOKEN, allow_loopback_http=True)
        self.addCleanup(self.cleanup_server)

    def cleanup_server(self):
        self.allow.set()
        self.server.shutdown()
        self.server.server_close()
        self.jobs.close()
        self.thread.join(2)

    def test_download_saves_files_on_caller_and_reuses_job_id(self):
        job = uuid.uuid4().hex
        self.client.submit(job, 3)
        self.client.submit(job, 3)
        result, output = download_job(self.client, job, self.root/'downloads', interval=.02, timeout=3)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(sorted(p.name for p in output.iterdir()), sorted(REPORT_FILES))
        self.assertEqual((output/'unified_review.json').read_bytes(), b'fixture report')
        self.assertEqual(self.calls, [3])

    def test_incomplete_still_delivers_current_reports(self):
        self.code = 2
        job = uuid.uuid4().hex
        self.client.submit(job, None)
        result, output = download_job(self.client, job, self.root/'downloads', interval=.02, timeout=3)
        self.assertEqual(result['status'], 'incomplete')
        self.assertTrue((output/'unified_review.xlsx').is_file())

    def test_failure_does_not_download_stale_reports(self):
        for name in REPORT_FILES:
            (self.work/name).write_bytes(b'older job')
        self.emit = False
        self.code = 2
        job = uuid.uuid4().hex
        self.client.submit(job, None)
        result, dest = download_job(self.client, job, self.root/'downloads', interval=.02, timeout=3)
        self.assertEqual(result['status'], 'failed')
        self.assertIsNone(dest)
        self.assertFalse((self.root/'downloads'/job).exists())

    def test_requires_auth_and_rejects_client_supplied_source(self):
        job = uuid.uuid4().hex
        req = urllib.request.Request(self.base+f'/abuse/v1/jobs/{job}', data=b'{}', method='PUT')
        with self.assertRaises(urllib.error.HTTPError) as unauth:
            urllib.request.urlopen(req, timeout=2)
        self.assertEqual(unauth.exception.code, 401)
        unauth.exception.close()
        req = urllib.request.Request(self.base+f'/abuse/v1/jobs/{job}',
              data=json.dumps({'source':'other folder'}).encode(), method='PUT',
              headers={'Authorization':'Bearer '+TOKEN, 'Content-Type':'application/json'})
        with self.assertRaises(urllib.error.HTTPError) as bad:
            urllib.request.urlopen(req, timeout=2)
        self.assertEqual(bad.exception.code, 400)
        bad.exception.close()
        self.assertFalse(self.calls)

    def test_only_one_job_at_a_time_and_job_id_rejects_changed_parameters(self):
        self.allow.clear()
        first = uuid.uuid4().hex
        self.client.submit(first, 1)
        for job,limit in ((first,2),(uuid.uuid4().hex,1)):
            with self.assertRaises(urllib.error.HTTPError) as busy:
                self.client.submit(job,limit)
            self.assertEqual(busy.exception.code,409)
            busy.exception.close()

    def test_https_uses_supplied_ca_and_saves_reports_end_to_end(self):
        import shutil
        import ssl
        import subprocess
        if not shutil.which('openssl'):
            self.skipTest('OpenSSL CLI unavailable for local TLS fixture')
        conf = self.root/'tls.cnf'
        conf.write_text("""[req]
prompt=no
distinguished_name=dn
x509_extensions=links
[dn]
CN=local-abuse-test
[links]
basicConstraints=critical,CA:TRUE
keyUsage=critical,digitalSignature,keyEncipherment,keyCertSign
extendedKeyUsage=serverAuth
subjectAltName=IP:127.0.0.1
""")
        cert, key = self.root/'cert.pem', self.root/'key.pem'
        subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-days','1',
                        '-config',str(conf),'-out',str(cert),'-keyout',str(key)],
                       check=True, capture_output=True, timeout=10)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        server = build_server(0, TOKEN, self.jobs, tls=context)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            base = f'https://127.0.0.1:{server.server_port}'
            with self.assertRaises(urllib.error.URLError):
                Client(base,TOKEN).health()
            c = Client(base,TOKEN,cert)
            self.assertEqual(c.health()['service'],'abuse-checker')
            job = uuid.uuid4().hex
            c.submit(job, 10)
            status, path = download_job(c, job, self.root/'tls-downloads', interval=.02, timeout=3)
            self.assertEqual(status['status'],'complete')
            self.assertTrue((path/'unified_review.xlsx').is_file())
        finally:
            server.shutdown()
            server.server_close()
            t.join(2)
