import csv
import glob
import os

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
COLS = ["item_id", "image_id", "rep", "cond", "image_rel", "mask_rel", "role", "fold", "group", "source", "set", "lm_ok",
        "lm_src", "fovea_x", "fovea_y", "od_x", "od_y"]


def main():
    rows = []
    for set_name, role, source in (("messidor2", "external_messidor2", "Messidor-2"), ("rfmid", "external_rfmid", "RFMiD")):
        for p in sorted(glob.glob(os.path.join(ROOT, "data_smoke", f"{set_name}_1024", "*.png"))):
            if p.endswith("_mask.png"):
                continue
            iid = os.path.splitext(os.path.basename(p))[0]
            rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
            rows.append(dict(item_id=iid, image_id=iid, rep=-1, cond="orig", image_rel=rel, mask_rel=rel[:-4] + "_mask.png",
                             role=role, fold=-1, group=iid, source=source, set=set_name, lm_ok=1, lm_src="smoke_synthetic",
                             fovea_x="512.000", fovea_y="512.000", od_x="820.000", od_y="500.000"))
    out = os.path.join(ROOT, "data_smoke", "j3x_items_external_smoke.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} smoke items -> {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
