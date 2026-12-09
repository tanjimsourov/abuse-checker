"""Only reuse finalized results for identical bytes and the active scanner signature."""
from copy import deepcopy
import hmac
import json
import os
from pathlib import Path
import re
import sqlite3
import threading

from check_content import ROOT, manifest
from live_progress import snapshot_digest

DIGEST = re.compile(r'[0-9a-f]{64}')


def is_digest(value):
    return isinstance(value, str) and bool(DIGEST.fullmatch(value))


class ActiveSignature:
    def __init__(self, cfg):
        self.cfg = deepcopy(cfg)
        if os.getenv('BATCH_FRAMES'):
            self.cfg['visual']['inference_batch_frames'] = int(os.environ['BATCH_FRAMES'])
        if os.getenv('QWEN_QUANTIZATION'):
            self.cfg['visual']['violence']['quantization'] = os.environ['QWEN_QUANTIZATION']
        self.lock = threading.Lock()
        self.paths, self.stamps, self.signature = None, None, None

    def inputs(self):
        visual = self.cfg['visual']
        n = Path(visual['nudenet']['model_path'])
        q = Path(visual['violence']['model_dir'])
        code = [ROOT/'tools'/f for f in ('check_content.py','content_checker/visual.py',
                                        'run_checker.py','catalog.py','gpu_dispatch.py')]
        # Check the same model files included in manifest (cache downloads excluded).
        return [*code,n,q,*sorted(p for p in q.rglob('*') if p.is_file() and '.cache' not in p.parts)]

    @staticmethod
    def stat_key(paths):
        stamps = []
        for p in paths:
            s = p.stat()
            stamps.append((s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns))
        return stamps

    def __call__(self):
        with self.lock:
            try:
                paths = self.inputs()
                stamps = self.stat_key(paths)
                if paths != self.paths or stamps != self.stamps:
                    value = manifest(self.cfg)['signature']
                    if paths != self.inputs() or stamps != self.stat_key(paths):
                        return None
                    self.paths,self.stamps,self.signature = paths,stamps,value
                return self.signature
            except (OSError,ValueError,KeyError):
                # If model files cannot be verified, reuse nothing.
                self.paths,self.stamps,self.signature = None,None,None
                return None


class ResultCache:
    def __init__(self, path, active):
        self.path = Path(path)
        self.active = active
        self._use("""CREATE TABLE IF NOT EXISTS results(
          signature TEXT NOT NULL, sha256 TEXT NOT NULL,
          abuse INTEGER NOT NULL, PRIMARY KEY (signature,sha256))""")

    def _use(self, sql, args=(), *, many=False):
        db = sqlite3.connect(self.path,timeout=15)
        try:
            with db:
                cur = db.executemany(sql,args) if many else db.execute(sql,args)
                return cur.fetchall()
        finally:
            db.close()

    def record(self, snap):
        sig, rows, receipt = snap['signature'], snap['rows'], snap['live_sha256']
        if not is_digest(sig) or not is_digest(receipt) or not hmac.compare_digest(
                receipt,snapshot_digest(sig,rows)):
            return
        updates = [(sig,r['sha256'],r['abuse']) for r in rows
                   if is_digest(r.get('sha256')) and type(r.get('abuse')) is int and r['abuse'] in (0,1)]
        # Disagreement under the same signature invalidates the result. A later
        # matching scan cannot accidentally turn a known conflict back into a hit.
        self._use("""INSERT INTO results VALUES (?,?,?)
            ON CONFLICT (signature,sha256) DO UPDATE
            SET abuse=CASE WHEN results.abuse=excluded.abuse THEN results.abuse ELSE -1 END""",
            updates,many=True)

    def restore(self, jobs_root):
        for root in Path(jobs_root).glob('*/live-final.json'):
            try:
                info = json.loads((root.parent/'status.json').read_text(encoding='utf-8'))
                snap = json.loads(root.read_text(encoding='utf-8'))
                if (info.get('status') in ('complete','incomplete') and
                        info.get('live_sha256') == snap.get('live_sha256')):
                    self.record(snap)
            except (OSError,ValueError,KeyError,TypeError):
                continue

    def lookup(self, requested):
        if (not isinstance(requested,list) or not 1<=len(requested)<=100
                or any(not is_digest(x) for x in requested)):
            raise ValueError('Expected 1–100 SHA-256 identifiers.')
        sig = self.active()
        if sig is None:
            return {'signature':None,'hits':{}}
        markers = ','.join('?' for _ in requested)
        rows = self._use(f"""SELECT sha256,abuse FROM results
          WHERE signature=? AND sha256 IN ({markers}) AND abuse IN (0,1)""",[sig,*requested])
        return {'signature':sig,'hits':dict(rows)}
