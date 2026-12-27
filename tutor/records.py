"""Read and write CSV records in the format used by the experiment tables."""
import csv


def write(path,records):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
