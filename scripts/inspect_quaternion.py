import numpy as np

from humodiff.data.loader import (
    list_motions,
    load_motion,
)
from humodiff.data.quaternion import (
    ensure_continuity,
    normalize_quaternion,
)


def count_sign_flips(q):
    dots = np.sum(q[:-1] * q[1:], axis=1)
    return int(np.sum(dots < 0))


def main():
    total_before = 0
    total_after = 0

    for path in list_motions():
        motion = load_motion(path)

        q = normalize_quaternion(motion[:, 3:7])

        before = count_sign_flips(q)

        corrected = ensure_continuity(q)

        after = count_sign_flips(corrected)

        total_before += before
        total_after += after

        print(f"{path.name:35s} | " f"Before: {before:5d} | " f"After: {after:5d}")

    print("\n=== QUATERNION SUMMARY ===")
    print("Sign flips before:", total_before)
    print("Sign flips after :", total_after)

    assert total_after == 0

    print("[PASS] Quaternion continuity")


if __name__ == "__main__":
    main()
