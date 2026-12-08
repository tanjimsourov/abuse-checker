"""Catalog / worker integration tests. CUDA and detector outputs are simulated."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from catalog import (append_event, attempts, connect, current_review, event_schema,
                     export, import_reviews, init_master, integrity, inventory,
                     latest, merge, partition, pending, record_status, REVIEW_FIELDS)
from check_content import sha, write
import gpu_dispatch

SIG='test-visual-signature'
POLICY='smc-family-1'


def result(path, status='complete', findings=None):
    return {'source':str(path),'source_sha256':sha(path),'signature':SIG,
            'status':status,'review_status':'ORANGE_REVIEW' if findings else 'UNVERIFIED_NO_FLAG',
            'duration_seconds':10,'findings':findings or []}


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.source=self.root/'inputs';self.source.mkdir()
        self.out=self.root/'reports';self.db=self.out/'progress.sqlite3'
        self.a=self.source/'a.mp4';self.a.write_bytes(b'a')
        self.b=self.source/'b.mp4';self.b.write_bytes(b'b')
        self.alias=self.source/'same-a.mp4';self.alias.write_bytes(b'a')
        with connect(self.db) as c:
            init_master(c);inventory(c,self.source,[self.a,self.b,self.alias],group_size=1)

    def add_visual(self,c,path,status='complete',findings=None):
        append_event(c,sha(path),SIG,'visual',status,result(path,status,findings),'0')

    def review_csv(self,rows):
        p=self.root/'reviewed.csv'
        with p.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=REVIEW_FIELDS);w.writeheader();w.writerows(rows)
        return p

    def review(self,p,decision='APPROVED',scope='full_video_and_audio',policy=POLICY):
        return dict(asset_id=sha(p),decision=decision,scope=scope,reviewer='Reviewer',reason='Reviewed original',policy_version=policy)

    def test_dedup_and_stable_groups(self):
        with connect(self.db) as c:
            self.assertEqual(c.execute('SELECT count(*) FROM assets').fetchone()[0],2)
            groups=dict(c.execute('SELECT asset_id,reporting_group FROM assets'))
            self.assertEqual(groups[sha(self.a)],1);self.assertEqual(groups[sha(self.b)],2)
            jobs=pending(c,SIG,2,False,2)
            self.assertEqual(sum(map(len,jobs)),2)
            a=next(j for q in jobs for j in q if j['asset_id']==sha(self.a))
            self.assertEqual(len(a['paths']),2)
            self.assertIn(a,jobs[partition(a['asset_id'],2)])
            new=self.source/'new.mp4';new.write_bytes(b'new')
            inventory(c,self.source,[new,self.b,self.alias,self.a],group_size=1)
            self.assertEqual(c.execute('SELECT reporting_group FROM assets WHERE asset_id=?',(sha(new),)).fetchone()[0],3)
            self.assertEqual(c.execute('SELECT reporting_group FROM assets WHERE asset_id=?',(sha(self.a),)).fetchone()[0],1)

    def test_more_than_one_reporting_group_is_dispatched(self):
        source=self.root/'many';source.mkdir();paths=[]
        for i in range(2501):
            p=source/f'{i:05}.mp4';p.write_bytes(str(i).encode());paths.append(p)
        with connect(self.root/'many.sqlite3') as c:
            init_master(c);inventory(c,source,paths,1000)
            jobs=pending(c,SIG,2,False,2)
            self.assertEqual(sum(map(len,jobs)),2501)
            self.assertEqual(len({j['asset_id'] for q in jobs for j in q}),2501)
            self.assertEqual(dict(c.execute('SELECT reporting_group,count(*) FROM assets GROUP BY reporting_group')),{1:1000,2:1000,3:501})
            self.assertEqual(sum(map(len,pending(c,SIG,2,False,2,limit=25))),50)

    def test_worker_merge_resume_gpu_reassignment_and_retry(self):
        w=self.out/'workers'/'gpu1.sqlite3'
        with connect(w) as c:
            event_schema(c)
            append_event(c,sha(self.a),SIG,'visual','complete',result(self.a),'1',event_id='a',finished_ns=100)
            append_event(c,sha(self.b),SIG,'visual','error',result(self.b,'error'),'1',event_id='b1',finished_ns=100)
        with connect(self.db) as c:
            merge(c,[w]);merge(c,[w]);self.assertEqual(attempts(c,sha(self.a),SIG),1)
            jobs=pending(c,SIG,2,False,1)[0]
            self.assertEqual([(j['asset_id'],j['visual_budget']) for j in jobs],[(sha(self.b),1)])
        with connect(w) as c:
            append_event(c,sha(self.b),SIG,'visual','error',result(self.b,'error'),'1',event_id='b2',finished_ns=100)
        with connect(self.db) as c:
            merge(c,[w]);self.assertEqual(attempts(c,sha(self.b),SIG),2)
            self.assertEqual(pending(c,SIG,2,False,1),[[]])
            self.assertEqual(pending(c,SIG,2,True,1)[0][0]['visual_budget'],1)
            self.assertEqual(sum(map(len,pending(c,'new-signature',2,False,2))),2)

    def test_partial_is_incomplete_and_explicit_retry_only(self):
        with connect(self.db) as c:
            self.add_visual(c,self.a,'partial')
            self.assertEqual(record_status('matching_attributes',latest(c,sha(self.a),SIG),None),'INCOMPLETE')
            self.assertEqual(sum(j['asset_id']==sha(self.a) for q in pending(c,SIG,2,False,2) for j in q),0)
            self.assertEqual(sum(j['asset_id']==sha(self.a) for q in pending(c,SIG,2,True,2) for j in q),1)

    def test_review_policy_and_exports(self):
        with connect(self.db) as c:
            self.add_visual(c,self.a);self.add_visual(c,self.b,findings=[{'category':'physical_fighting','timestamp_s':2,'pass':1}])
            self.assertEqual(record_status('matching_attributes',latest(c,sha(self.a),SIG),None),'UNVERIFIED_NO_FLAG')
            self.assertEqual(record_status('matching_attributes',latest(c,sha(self.b),SIG),None),'ORANGE_REVIEW')
            first=export(c,self.out,SIG,POLICY)
            self.assertEqual(first['playback_eligible'],0)
            self.assertEqual(import_reviews(c,self.review_csv([self.review(self.a),self.review(self.b,'CONFIRMED_EXPLICIT','flagged_scene')]),POLICY),2)
            summary=export(c,self.out,SIG,POLICY)
            self.assertEqual(summary['playback_eligible'],2)
            self.assertEqual(summary['content_counts'],{'GREEN_REVIEWED':2,'RED_CONFIRMED':1})
            self.assertIsNone(current_review(c,sha(self.a),'future-policy'))
            self.assertEqual(record_status('matching_attributes',None,current_review(c,sha(self.a),POLICY)),'INCOMPLETE')
            self.assertEqual(record_status('matching_attributes',None,current_review(c,sha(self.b),POLICY)),'RED_CONFIRMED')
            records=[json.loads(line) for line in (self.out/'catalog.jsonl').read_text().splitlines()]
            self.assertEqual(len(records),3);self.assertTrue(all(r['playback_eligible']==(r['content_status']=='GREEN_REVIEWED') for r in records))
            self.assertTrue((self.out/'unified_review.xlsx').is_file());self.assertTrue((self.out/'unified_review.csv').is_file())
            with (self.out/'review_template.csv').open(encoding='utf-8-sig') as f:self.assertEqual(len(list(csv.DictReader(f))),2)
            self.assertEqual(import_reviews(c,self.review_csv([self.review(self.a,'PENDING')]),POLICY),1)
            self.assertEqual(export(c,self.out,SIG,POLICY)['playback_eligible'],0)
            with (self.out/'review_audit.csv').open(encoding='utf-8-sig') as f:self.assertEqual(len(list(csv.DictReader(f))),3)

    def test_review_import_atomic_and_validates_scope_policy_hash(self):
        with connect(self.db) as c:
            for bad in (self.review(self.b,scope='sampled_frames'),self.review(self.b,policy='wrong'),dict(self.review(self.b),reason=''),dict(self.review(self.b),asset_id='0'*64)):
                with self.assertRaises(ValueError):import_reviews(c,self.review_csv([self.review(self.a),bad]),POLICY)
                self.assertEqual(c.execute('SELECT count(*) FROM reviews').fetchone()[0],0)
            # Same-size same-mtime replacement: reviewed bytes must still be checked.
            st=self.alias.stat();self.alias.write_bytes(b'z');os.utime(self.alias,ns=(st.st_atime_ns,st.st_mtime_ns))
            with self.assertRaises(ValueError):import_reviews(c,self.review_csv([self.review(self.a)]),POLICY)
            self.assertEqual(c.execute('SELECT count(*) FROM reviews').fetchone()[0],0)

    def test_changed_and_missing_source_ineligible(self):
        with connect(self.db) as c:
            self.add_visual(c,self.a);import_reviews(c,self.review_csv([self.review(self.a)]),POLICY)
            self.a.write_bytes(b'changed');self.alias.unlink()
            self.assertEqual(export(c,self.out,SIG,POLICY)['playback_eligible'],0)
            inventory(c,self.source,[self.a,self.b],1,verify=True)
            summary=export(c,self.out,SIG,POLICY)
            self.assertEqual(summary['playback_eligible'],0)
            row=c.execute('SELECT * FROM paths WHERE path=?',(str(self.alias),)).fetchone()
            self.assertEqual(integrity(row),'missing')

    def test_dispatch_worker_checkpoints_with_simulated_gpu(self):
        with connect(self.db) as c: jobs=pending(c,SIG,2,False,1)[0]
        worker_db=self.out/'workers'/'test.sqlite3'
        plan=self.out/'plan.json';write(plan,dict(config={},gpu=0,signature=SIG,threads=2,doctor=False,jobs=jobs,database=str(worker_db)))
        calls=[]
        def fake_screen(p,cfg,sig,analyzer):
            calls.append(p)
            return result(p)
        with patch.object(gpu_dispatch,'gpu_preflight'),patch.object(gpu_dispatch,'make_analyzer',return_value=object()) as load,patch.object(gpu_dispatch,'screen',side_effect=fake_screen):
            self.assertEqual(gpu_dispatch.worker(plan),0);self.assertEqual(load.call_count,1)
        self.assertEqual(len(calls),2)
        with connect(self.db) as c:
            merge(c,[worker_db]);self.assertEqual(pending(c,SIG,2,False,1),[[]]);self.assertEqual(export(c,self.out,SIG,POLICY)['content_counts'],{'UNVERIFIED_NO_FLAG':3})

    def test_dispatch_main_fake_gpu_integration_and_resume(self):
        from check_content import DEFAULT_CONFIG
        cfg=json.loads(DEFAULT_CONFIG.read_text());cfg['reports']=str(self.out/'content-checker');cfg['models_base']=str(self.root);cfg['reporting_group_size']=1
        config_file=self.root/'config.json';write(config_file,cfg)
        calls=[]
        def simulate(args,cfg,sig,jobs,workers_dir,**kwargs):
            for i,q in enumerate(jobs):
                calls.extend(q)
                if not q:continue
                with connect(workers_dir/f'sim-{i}.sqlite3') as c:
                    event_schema(c)
                    for j in q:
                        r=result(Path(j['paths'][0]['path']));append_event(c,j['asset_id'],sig,'visual','complete',r,i)
            return True
        args=['--source',str(self.source),'--config',str(config_file),'--gpus','0,1']
        with patch.object(gpu_dispatch,'prepare_models'),patch.object(gpu_dispatch,'manifest',return_value={'signature':SIG}),patch.object(gpu_dispatch,'launch_workers',side_effect=simulate):
            self.assertEqual(gpu_dispatch.main(args),0);self.assertEqual(len(calls),2)
            self.assertEqual(gpu_dispatch.main(args[:-2]+['--gpus','0']),0);self.assertEqual(len(calls),2)
        self.assertEqual(json.loads((self.out/'summary.json').read_text())['paths'],3)

    def test_gpu_mapping_does_not_escape_visible_devices(self):
        self.assertEqual(gpu_dispatch.gpu_visibility([0,1],'2,5'),['2','5'])
        with self.assertRaises(ValueError):gpu_dispatch.gpu_visibility([1],'2')
        with self.assertRaises(Exception):gpu_dispatch.gpu_list('0,0')


if __name__=='__main__':unittest.main()
