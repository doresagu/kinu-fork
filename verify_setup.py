#!/usr/bin/env python3
"""verify_setup.py — kinu_fork のセットアップ検証（買い手の Muse が実行する）。

フォークのパッケージを展開したフォルダで実行する：
    python verify_setup.py [--smoke 歌声.wav]

確認すること：
  1. 必須ファイルが揃っているか
  2. SHA256SUMS.txt と全ファイルのハッシュが一致するか（改変・破損の検出）
  3. 必要な Python ライブラリが import できるか
  4. モデル（ONNX）が全部読み込めるか
  5. --smoke に歌声ファイルを渡すと、実際に解析して音符が取れるか

終了コード：0 = 全て合格 / 1 = どこか不合格（理由を表示）
"""
import argparse
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

REQUIRED = [
    "kinu_fork.py",
    "models/fcpe.onnx",
    "models/pc_nsf_hifigan.onnx",
    "models/cent_table.bin",
    "models/mel_filterbank.bin",
    "models/GAME/config.json",
    "models/GAME/encoder.onnx",
    "models/GAME/estimator.onnx",
    "models/GAME/segmenter.onnx",
    "models/GAME/bd2dur.onnx",
    "models/GAME/dur2bd.onnx",
    "LICENSE",
    "LICENSE-CC-BY-NC-SA-4.0.txt",
]

MODELS = [
    "models/fcpe.onnx",
    "models/pc_nsf_hifigan.onnx",
    "models/GAME/encoder.onnx",
    "models/GAME/estimator.onnx",
    "models/GAME/segmenter.onnx",
    "models/GAME/bd2dur.onnx",
    "models/GAME/dur2bd.onnx",
]

fails = []


def check(label, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not ok:
        fails.append(label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", default=None, help="歌声 wav で解析スモークテスト")
    args = ap.parse_args()

    # 1. 必須ファイル
    missing = [p for p in REQUIRED if not os.path.isfile(os.path.join(HERE, p))]
    check("必須ファイル", not missing, ("不足: " + ", ".join(missing)) if missing else f"{len(REQUIRED)} 件")

    # 2. ハッシュ照合
    sums_path = os.path.join(HERE, "SHA256SUMS.txt")
    if os.path.isfile(sums_path):
        bad, n = [], 0
        with open(sums_path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                want, _, rel = line.partition(" ")
                rel = rel.strip().lstrip("*")
                p = os.path.join(HERE, rel)
                if not os.path.isfile(p):
                    bad.append(rel + "（なし）")
                    continue
                h = hashlib.sha256()
                with open(p, "rb") as fp:
                    for chunk in iter(lambda: fp.read(1 << 20), b""):
                        h.update(chunk)
                n += 1
                if h.hexdigest() != want.strip():
                    bad.append(rel)
        check("ファイルのハッシュ照合", not bad,
              ("不一致: " + ", ".join(bad)) if bad else f"{n} 件すべて一致")
    else:
        check("ファイルのハッシュ照合", False, "SHA256SUMS.txt がない")

    # 3. ライブラリ
    for mod in ("numpy", "scipy", "soundfile", "onnxruntime"):
        try:
            __import__(mod)
            check(f"ライブラリ {mod}", True)
        except Exception as e:
            check(f"ライブラリ {mod}", False, str(e)[:80])

    # 4. モデルの読み込み
    try:
        import onnxruntime as ort
        for rel in MODELS:
            ort.InferenceSession(os.path.join(HERE, rel),
                                 providers=["CPUExecutionProvider"])
        check("モデルの読み込み", True, f"{len(MODELS)} 件")
    except Exception as e:
        check("モデルの読み込み", False, str(e)[:120])

    # 5. スモーク（任意）
    if args.smoke:
        import subprocess
        plan = os.path.join(HERE, "_smoke_plan.json")
        r = subprocess.run(
            [sys.executable, os.path.join(HERE, "kinu_fork.py"),
             "analyze", args.smoke, "--plan", plan],
            capture_output=True, text=True)
        notes = 0
        if os.path.isfile(plan):
            import json
            with open(plan) as f:
                notes = len(json.load(f).get("notes", []))
            os.remove(plan)
        check("解析スモークテスト", r.returncode == 0 and notes > 0,
              f"音符 {notes} 個" if notes else (r.stderr or r.stdout)[-160:])

    print()
    if fails:
        print(f"結果: 不合格（{len(fails)} 件）: " + " / ".join(fails))
        return 1
    print("結果: すべて合格。フォークは使える状態です。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
