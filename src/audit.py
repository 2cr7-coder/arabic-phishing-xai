"""python -m src.audit  ->  أرقام البروبوزل من الداتا الخام."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .config import LENGTH_THRESHOLD
from .data import load_raw


def main():
    df = load_raw()
    n = len(df)
    y, L = df["y"].to_numpy(), df["char_len"].to_numpy()

    print(f"[1] الصفوف={n} | فيشنج={int(y.sum())} | سليم={int((y == 0).sum())}")
    print(f"[2] متوسط الطول: فيشنج={L[y == 1].mean():.1f} | سليم={L[y == 0].mean():.1f}")

    dups = df[df.duplicated("norm")]
    print(f"[3] تكرار تام بعد normalization: {len(dups)} -> فريد={n - len(dups)} "
          f"| حسب الفئة: {dups['y'].value_counts().to_dict()}")
    nun = df.groupby("norm")["y"].nunique()
    print(f"[4] نصوص بتسميتين مختلفتين: {int((nun > 1).sum())}")

    def rule(frame, t):
        yy, ll = frame["y"].to_numpy(), frame["char_len"].to_numpy()
        p = (ll > t).astype(int)
        return accuracy_score(yy, p), f1_score(yy, p, average="macro"), int((p != yy).sum())

    acc, mf1, err = rule(df, LENGTH_THRESHOLD)
    print(f"[5] قاعدة len>{LENGTH_THRESHOLD} على الخام: acc={acc:.4f} "
          f"({n - err}/{n}) macroF1={mf1:.3f} أخطاء={err}")
    print(f"    دقة الفئة الأكبر (مرجع): {max(y.mean(), 1 - y.mean()):.4f}")

    u = df.drop_duplicates("norm")
    acc_u, mf1_u, err_u = rule(u, LENGTH_THRESHOLD)
    print(f"    على الفريد ({len(u)}): acc={acc_u:.4f} macroF1={mf1_u:.3f} أخطاء={err_u}")

    best_t = max(range(50, 501, 10),
                 key=lambda t: accuracy_score(y, (L > t).astype(int)))
    print(f"    أفضل threshold على نفس الداتا (in-sample): {best_t} "
          f"acc={accuracy_score(y, (L > best_t).astype(int)):.4f}")
    if best_t != LENGTH_THRESHOLD:
        print(f"    [تنبيه] best_t != {LENGTH_THRESHOLD}. عدّل البروبوزل أو الـ config.")

    u = u.assign(opening=u["norm"].str[:25])
    print("[6] أكتر بدايات متكررة (فئة، أول 25 حرف، العدد):")
    print(u.groupby(["y", "opening"]).size().sort_values(ascending=False)
          .head(8).to_string())
    print("\nشبه التكرار والتسريب: python -m src.splits")


if __name__ == "__main__":
    main()