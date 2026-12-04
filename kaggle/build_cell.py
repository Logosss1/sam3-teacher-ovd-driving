"""把脚本拼成 Kaggle 笔记本里的一个代码格（粘贴用）。python3 build_cell.py kaggle_train2.py train_lora.py > cell.txt"""
import sys
main, others = sys.argv[1], sys.argv[2:]
out = ["# 把脚本写到 /kaggle/working/stage2/（内容和仓库 kaggle/ 里的文件一样），然后运行",
       "import os", 'os.makedirs("/kaggle/working/stage2", exist_ok=True)']
for f in others + [main]:
    src = open(f).read()
    assert "'''" not in src, f
    out.append(f"open('/kaggle/working/stage2/{f}', 'w').write(r'''{src}''')")
out.append(f"!python -u /kaggle/working/stage2/{main}")
print("\n".join(out))
