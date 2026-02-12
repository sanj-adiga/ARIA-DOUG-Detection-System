import os, random

ROOT = "/Users/taliamegidish/Desktop/CAPSTONE1/VisDrone2020-CC"

def main(val_ratio=0.15, seed=42):
    trainlist = os.path.join(ROOT, "trainlist.txt")
    with open(trainlist, "r") as f:
        seqs = [l.strip() for l in f if l.strip()]

    random.seed(seed)
    random.shuffle(seqs)

    n_val = max(1, int(len(seqs) * val_ratio))
    val = sorted(seqs[:n_val])
    train = sorted(seqs[n_val:])

    out_dir = os.path.join(ROOT, "splits")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "train_seqs.txt"), "w") as f:
        f.write("\n".join(train) + "\n")
    with open(os.path.join(out_dir, "val_seqs.txt"), "w") as f:
        f.write("\n".join(val) + "\n")

    print("train seqs:", len(train))
    print("val seqs:", len(val))
    print("val:", val)

if __name__ == "__main__":
    main()
