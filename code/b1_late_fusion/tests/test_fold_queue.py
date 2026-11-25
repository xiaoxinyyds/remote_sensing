"""Offline queue checks: adopt live training, certify completion and stay serial."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'server'))
import run_folds as queue


class FakeNotifier:
    def __init__(self): self.events=[]; self.accepted=set()
    def notify(self,event,title,body):
        self.events.append(event)
        status='already_sent' if event in self.accepted else 'sent'
        self.accepted.add(event)
        return {'status':status,'event_id':event}
    def flush_pending(self): return {'results':[],'pending_count':0}


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='oatf_queue_test_')
        self.root=Path(self.temp.name)
        self.project=self.root/'project';self.project.mkdir()
        self.results=self.root/'results';self.results.mkdir()
    def tearDown(self): self.temp.cleanup()
    def runner(self,**kwargs):
        return queue.QueueRunner(self.project,self.root/'data',self.results,notifier=kwargs.pop('notifier',FakeNotifier()),poll_seconds=.001,**kwargs)
    def fixture(self,fold=1,epoch=100,progress_epoch=67):
        run=self.results/f'fold_{fold}';run.mkdir(exist_ok=True)
        ids=[fold*100,fold*100+1]
        identity={'baseline':'B1-late','experiment_fold':fold,'smoke_run':False,'effective_epochs':100,
            'max_train_batches':None,'max_val_batches':None,'split_ids_sha256':{'test':queue.canonical_sha256(ids)}}
        queue.atomic_json(run/'run_config.json',{'run_identity':identity,'smoke_run':False,'effective_epochs':100})
        queue.atomic_json(run/'progress.json',{'status':'complete','phase':'test_complete','epoch':progress_epoch})
        queue.atomic_json(run/'split_patch_ids.json',{'test':ids})
        (run/'last.pt').write_bytes(b'last');(run/'best.pt').write_bytes(f'best{fold}'.encode())
        last={'run_identity':identity,'epoch':epoch,'best_epoch':67}
        best={'run_identity':identity,'epoch':67}
        matrix=[[0]*19 for _ in range(19)];matrix[0][0]=2
        report={'phase':'test','checkpoint':str((run/'best.pt').resolve()),'checkpoint_sha256':queue.file_sha256(run/'best.pt'),
            'checkpoint_epoch':67,'trained_run_identity':identity,'sample_count':2,'expected_sample_count':2,
            'confusion_matrix':matrix,'metrics':{'mIoU':100.,'OA':100.,'valid_pixels':2}}
        queue.atomic_json(run/'test_results.json',report)
        return run,last,best,report

    def test_progress_complete_does_not_certify_missing_checkpoints(self):
        run=self.results/'fold_1';run.mkdir()
        queue.atomic_json(run/'progress.json',{'status':'complete','phase':'complete','epoch':100})
        self.assertEqual(queue.training_evidence(run,1)['status'],'incomplete')

    def test_last_epoch_must_be_100_and_test_progress_can_use_best_epoch(self):
        run,last,best,_=self.fixture(epoch=71)
        with patch.object(queue,'_load_checkpoint',side_effect=lambda p:last if p.name=='last.pt' else best):
            self.assertEqual(queue.training_evidence(run,1)['status'],'incomplete')
            last['epoch']=100
            evidence=queue.training_evidence(run,1)
            self.assertEqual(evidence['status'],'complete')
            self.assertEqual(evidence['progress']['epoch'],67)
            report=queue.validate_test_results(run,1,evidence)
            self.assertEqual(report['sample_count'],2)

    def test_test_must_match_best_checkpoint_and_cover_every_test_id(self):
        run,last,best,report=self.fixture()
        with patch.object(queue,'_load_checkpoint',side_effect=lambda p:last if p.name=='last.pt' else best):
            evidence=queue.training_evidence(run,1)
            for key,value in [('sample_count',1),('checkpoint_sha256','wrong'),('checkpoint_epoch',66)]:
                changed=dict(report);changed[key]=value
                queue.atomic_json(run/'test_results.json',changed)
                self.assertIsNone(queue.validate_test_results(run,1,evidence))

    def test_live_training_is_adopted_without_launching_duplicate(self):
        run=self.results/'fold_1';run.mkdir();(run/'launcher.pid').write_text('123')
        instance=self.runner(sleep_fn=lambda _:None)
        instance._launch=Mock(side_effect=AssertionError('duplicate'))
        with patch.object(queue,'matching_training_pid',side_effect=[True,False]),patch.object(queue,'probe_training_lock',side_effect=[True,False]),patch.object(queue,'process_started_at',return_value=0):
            self.assertTrue(instance._wait_existing(1))
        instance._launch.assert_not_called()
        self.assertEqual(instance.state['status'],'waiting_existing')

    def test_incomplete_existing_process_cannot_advance_or_restart_silently(self):
        instance=self.runner()
        instance._wait_existing=Mock(return_value=True)
        instance._launch=Mock()
        with patch.object(queue,'training_evidence',return_value={'status':'incomplete','reason':'epoch71'}):
            with self.assertRaises(queue.QueueFailure): instance._run_fold(1)
        instance._launch.assert_not_called()

    def test_nonzero_child_exit_is_an_error(self):
        instance=self.runner(preflight_fn=lambda *a:None)
        child=Mock();child.poll.return_value=1
        with self.assertRaises(queue.QueueFailure): instance._wait_for_child(child,1,started=0)

    def test_serial_train_test_order_and_notifications_2_4_5(self):
        notifier=FakeNotifier();instance=self.runner(notifier=notifier)
        trained=set();tested=set();order=[]
        instance._wait_existing=Mock(return_value=False)
        def launch(fold,*,evaluate):
            self.assertEqual(tested,set(range(1,fold)))
            if evaluate:
                self.assertIn(fold,trained);tested.add(fold);order.append(('test',fold))
            else:
                trained.add(fold);order.append(('train',fold))
        instance._launch=launch
        def evidence(path,fold): return {'status':'complete' if fold in trained else 'incomplete'}
        def report(path,fold,*unused):
            return {'metrics':{'mIoU':60.+fold,'OA':80.},'checkpoint_epoch':67,'sample_count':2} if fold in tested else None
        overall={'primary':{'mIoU':63.,'OA':80.}}
        with patch.object(queue,'training_evidence',side_effect=evidence),patch.object(queue,'validate_test_results',side_effect=report),patch.object(queue,'aggregate_results',return_value=overall):
            self.assertEqual(instance.run(),0)
        self.assertEqual(order,[(mode,fold) for fold in range(1,6) for mode in ('train','test')])
        self.assertEqual(notifier.events,['b1_fold_2_complete','b1_fold_4_complete','b1_fold_5_complete'])
        self.assertEqual(instance.state['done_folds'],[1,2,3,4,5])
        self.assertEqual(instance.state['status'],'complete')

    def test_queue_failure_does_not_continue_to_next_fold(self):
        instance=self.runner();order=[]
        def fail(fold): order.append(fold);raise queue.QueueFailure('OOM')
        instance._run_fold=fail
        self.assertEqual(instance.run(),1)
        self.assertEqual(order,[1])
        self.assertEqual(instance.state['status'],'failed')

    def test_normal_queue_stop_never_terminates_training_child(self):
        instance=self.runner(stop_requested=lambda:True)
        child=Mock();instance.current_process=child;instance.current_pid=123
        self.assertEqual(instance.run(),0)
        self.assertEqual(instance.state['status'],'queue_stopped')
        child.terminate.assert_not_called();child.kill.assert_not_called()

    def test_aggregate_uses_sum_of_five_full_test_matrices(self):
        checkpoints={}
        for fold in range(1,6):
            run,last,best,_=self.fixture(fold)
            checkpoints[str(run/'last.pt')]=last;checkpoints[str(run/'best.pt')]=best
        with patch.object(queue,'_load_checkpoint',side_effect=lambda p:checkpoints[str(p)]):
            summary=queue.aggregate_results(self.results)
        self.assertEqual(summary['total_test_samples'],10)
        self.assertEqual(summary['primary']['mIoU'],100.)
        matrix=json.loads((self.results/'overall_confusion_matrix.json').read_text())
        self.assertEqual(matrix[0][0],10)


if __name__=='__main__': unittest.main(verbosity=2)
