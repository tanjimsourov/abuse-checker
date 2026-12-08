"""Bounded staging for one scanning batch and one prefetched batch."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import threading
from uuid import uuid4

from check_content import write

ID = re.compile(r'[0-9a-f]{32}')
DIGEST = re.compile(r'[0-9a-f]{64}')
BATCH_ROUTE = re.compile(r'/abuse/v1/batches/([0-9a-f]{32})(?:/(start|ack|files/([0-9]{1,3})))?')
MAX_BATCH_FILES = 100


class BatchError(ValueError):
    def __init__(self, message, code=400):
        super().__init__(message)
        self.code = code


def safe_path(name):
    if not isinstance(name,str) or not 1 <= len(name) <= 512:
        raise BatchError('Invalid relative input path.')
    if any(c in name for c in '\\:') or any(ord(c)<32 or ord(c)==127 for c in name):
        raise BatchError('Invalid relative input path.')
    p = PurePosixPath(name)
    if (p.is_absolute() or p.as_posix() != name or not p.parts or '..' in p.parts
            or p.suffix.lower() != '.mp4' or any(len(x.encode('utf-8'))>240 for x in p.parts)):
        raise BatchError('Use a safe relative MP4 path.')
    return p


class BatchStore:
    def __init__(self, root, max_bytes, reserve):
        self.root = Path(root)
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.max_bytes, self.reserve = max_bytes, reserve
        self.lock = threading.RLock()
        self.transfer = threading.Lock()

    def folder(self, batch):
        if not ID.fullmatch(batch):
            raise BatchError('Invalid batch ID.')
        return self.root/batch

    def videos(self, batch):
        return self.folder(batch)/'videos'

    def meta(self, batch):
        try:
            return json.loads((self.folder(batch)/'manifest.json').read_text(encoding='utf-8'))
        except FileNotFoundError as exc:
            raise BatchError('Unknown batch.',404) from exc

    def target(self, batch, rec):
        return self.videos(batch)/safe_path(rec['path'])

    def info(self, batch):
        with self.lock:
            old = self.meta(batch)
            missing = [] if old['released'] else [
                i for i, rec in enumerate(old['files']) if not self.target(batch,rec).is_file()]
            return {'batch_id':batch,'missing':missing,'ready':not missing and not old['released'],
                    'released':old['released']}

    def declare(self, batch, files):
        if not isinstance(files,list) or not 1 <= len(files) <= MAX_BATCH_FILES:
            raise BatchError('Declare between 1 and 100 MP4 files per batch.')
        names=set(); total=0
        for item in files:
            if not isinstance(item,dict) or set(item)!={'path','bytes','sha256'}:
                raise BatchError('A file needs path, bytes and sha256.')
            path = safe_path(item['path']).as_posix()
            if path in names or type(item['bytes']) is not int or item['bytes'] < 1:
                raise BatchError('Duplicate path or invalid size.')
            if not isinstance(item['sha256'],str) or not DIGEST.fullmatch(item['sha256']):
                raise BatchError('Invalid SHA-256.')
            names.add(path); total+=item['bytes']
        if any(str(parent) in names for name in names for parent in PurePosixPath(name).parents):
            raise BatchError('An input path conflicts with a directory path.')
        if total > self.max_bytes:
            raise BatchError('Batch exceeds the configured staging byte limit.',413)
        with self.lock:
            folder = self.folder(batch)
            if (folder/'manifest.json').is_file():
                if files != self.meta(batch)['files']:
                    raise BatchError('This batch ID has a different inventory.',409)
                return self.info(batch)
            active = sum(not self.meta(d.name)['released'] for d in self.root.iterdir()
                         if ID.fullmatch(d.name) and (d/'manifest.json').is_file())
            if active >= 2:
                raise BatchError('Two uploaded batches are already staged.',409)
            folder.mkdir(mode=0o700, exist_ok=True)
            self.videos(batch).mkdir(mode=0o700, exist_ok=True)
            write(folder/'manifest.json', {'files':files, 'released':False})
            return self.info(batch)

    def put(self, batch, index, stream, length):
        # One streaming upload at a time; scan/status/download run independently.
        if not self.transfer.acquire(blocking=False):
            raise BatchError('Another upload is in progress.',409)
        tmp = None
        try:
            with self.lock:
                old = self.meta(batch)
                if old['released'] or not 0 <= index < len(old['files']):
                    raise BatchError('Batch released or unknown file slot.',409)
                rec = old['files'][index]
                target = self.target(batch,rec)
                if length != rec['bytes']:
                    raise BatchError('Upload length differs from the manifest.')
                if target.is_file():
                    return {'uploaded':True}
                if shutil.disk_usage(self.root).free < length+self.reserve:
                    raise BatchError('Insufficient free staging space on the GPU host.',507)
                target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                tmp = self.folder(batch)/('.upload-'+uuid4().hex)
            remaining = length
            digest = hashlib.sha256()
            with tmp.open('xb') as out:
                while remaining:
                    data = stream.read(min(1024*1024,remaining))
                    if not data:
                        raise BatchError('Upload ended before the declared length.')
                    digest.update(data);out.write(data);remaining-=len(data)
                if digest.hexdigest()!=rec['sha256']:
                    raise BatchError('Upload SHA-256 mismatch.',422)
                out.flush();os.fsync(out.fileno())
            with self.lock:
                if self.meta(batch)['released']:
                    raise BatchError('Batch already released.',409)
                os.replace(tmp,target)
            return {'uploaded':True}
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)
            self.transfer.release()

    def release(self,batch,receipt,job):
        if (not job or job.get('status') not in {'complete','incomplete'}
                or not job.get('reports_available') or not isinstance(receipt,str)
                or not DIGEST.fullmatch(receipt) or receipt != job.get('report_sha256')):
            raise BatchError('Cannot remove staged videos without the matching report receipt.',409)
        with self.lock:
            old = self.meta(batch)
            if not old['released']:
                subtree = self.videos(batch)
                if subtree.exists():
                    shutil.rmtree(subtree)
                write(self.folder(batch)/'manifest.json', {**old,'released':True})
            return {'released':True}
