"""Retry only pending ServerChan events; never create training jobs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import signal
import threading
from run_folds import FileLock, atomic_json, utc_now
from serverchan_notify import ServerChanNotifier


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-root',type=Path,required=True)
    parser.add_argument('--credential-file',type=Path,default=Path(__file__).resolve().parent/'secrets/serverchan_sendkey.txt')
    parser.add_argument('--poll-seconds',type=float,default=30)
    args=parser.parse_args()
    if args.poll_seconds <= 0:
        raise ValueError('poll-seconds must be positive')
    state=args.result_root/'queue'
    stop=threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *unused: stop.set())
    with FileLock(state/'.notifier.lock'):
        notifier=ServerChanNotifier(args.credential_file,state/'notification_outbox.json')
        while not stop.is_set():
            result=notifier.flush_pending()
            atomic_json(state/'notifier_status.json',{'updated_at_utc':utc_now(),'status':'running',**result})
            stop.wait(args.poll_seconds)
        atomic_json(state/'notifier_status.json',{'updated_at_utc':utc_now(),'status':'stopped'})


if __name__=='__main__':
    main()
