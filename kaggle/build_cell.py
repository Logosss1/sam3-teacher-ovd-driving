"""Pack scripts into one Kaggle notebook code cell (for pasting). python3 build_cell.py kaggle_train2.py train_lora.py > cell.txt"""
import sys
main, others = sys.argv[1], sys.argv[2:]
out = ["# write the scripts to /kaggle/working/stage2/ (same content as the files in kaggle/ of the repo), then run",
       "import os", 'os.makedirs("/kaggle/working/stage2", exist_ok=True)']
for f in others + [main]:
    src = open(f).read()
    assert "'''" not in src, f
    out.append(f"open('/kaggle/working/stage2/{f}', 'w').write(r'''{src}''')")
out.append(f"!python -u /kaggle/working/stage2/{main}")
print("\n".join(out))
