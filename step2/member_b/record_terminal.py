"""Pair existing, unmodified macOS Terminal screenshots with zsh run records.

This command writes only text records. It never creates or edits an image.
"""
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from PIL import Image

B=Path(__file__).resolve().parent
LOG=B/'private/terminal'
OUT=B/'deliverables/命令与截图'
COMMANDS=[
    '.venv/bin/python step2/member_b/evaluate_predictions.py --predictions step2/member_b/private/step1_inputs --resources ../step0交接资源',
    '.venv/bin/python step2/member_b/prepare_delivery.py --stats',
    '.venv/bin/python step2/member_b/prepare_delivery.py --summary',
    '.venv/bin/python step2/member_b/supplement.py',
    '.venv/bin/python step2/member_b/frozen_drift.py',
    '.venv/bin/python step2/member_b/audit_supplement.py',
    '.venv/bin/python step2/member_b/review_regressions.py',
    'step2/member_b/private/val_work/.venv/bin/python -u -B step2/member_b/reproduce_frozen.py --brief',
]


def main():
    rows=[]
    for i,command in enumerate(COMMANDS,1):
        stem=f'{i:02d}'
        cmd=(LOG/(stem+'.command')).read_text().strip()
        suffix=(' 2>"$log.err"' if i==8 else '')+' | tee "$log"'
        if cmd!=command+suffix:raise ValueError('Unexpected command '+stem)
        status,time=(LOG/(stem+'.done')).read_text().split()
        start=float((LOG/(stem+'.start')).read_text())
        duration=round(float(time)-start,3)
        if int(status) or duration<=0:raise RuntimeError('Failed command '+stem)
        output=(LOG/stem).read_text()
        if not output.strip() or re.search(r'Traceback|/Users/|sample_id|patient_id|\b[BR]0\d\b',output):
            raise ValueError('Review output before publication '+stem)
        image=OUT/(stem+'_命令与结果.png')
        with Image.open(image) as check:
            if check.format!='PNG' or check.width<800 or check.height<110:raise ValueError('Check capture '+stem)
            size=check.size
            check.verify()
        if image.stat().st_mtime+1<float(time):
            raise ValueError('Screenshot predates the end of this run '+stem)
        stamp=datetime.fromtimestamp(start,ZoneInfo('Asia/Shanghai')).isoformat(timespec='milliseconds')
        rows.append(dict(index=i,started=stamp,command=command.split(),shell_command=cmd,output=output,
                         exit_code=int(status),elapsed_seconds=duration,capture='macOS Terminal window',
                         screenshot=image.name,screenshot_pixels=list(size),
                         screenshot_sha256=hashlib.sha256(image.read_bytes()).hexdigest()))
    for row in rows:
        file=OUT/f"{row['index']:02d}_execution.txt"
        file.write_text(f"Started: {row['started']}\nCommand: {row['shell_command']}\n\n{row['output'].rstrip()}\n\n"
                        f"Exit: {row['exit_code']}\nElapsed: {row['elapsed_seconds']} s\n"
                        f"Screenshot SHA-256: {row['screenshot_sha256']}\n")
    (OUT/'execution_log.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    print(f'Checked {len(rows)} completed commands and their original window captures.')


if __name__=='__main__':main()
