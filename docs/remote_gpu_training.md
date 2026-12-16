# HUMODIFF remote GPU training

Panduan ini menjalankan satu proses training FP32 pada satu GPU NVIDIA untuk pilot V0.1. Periksa dahulu OS, arsitektur, izin GPU, dan Python pada host. Contoh shell memakai Bash di lingkungan Linux yang memiliki akses CUDA, termasuk WSL2 bila host dan administrator mendukungnya. Isi placeholder berdasarkan host Anda.

## D. Lingkungan dan transfer

Pada komputer lokal, isi nama SSH. Hubungkan secara manual dan pilih direktori proyek baru pada host.

```bash
remote_ssh='<USERNAME>@<HOSTNAME>'
ssh "$remote_ssh"
```

Pada host GPU, lakukan pemeriksaan dan siapkan direktori tujuan. Ganti `<ABS_REMOTE_PROJECT_PATH>` dengan direktori absolut yang Anda miliki. Pilih executable Python setelah memeriksa kompatibilitas wheel PyTorch, minimal sesuai `requires-python` proyek. `nvidia-smi` harus melihat GPU dan driver. Pencocokan wheel memerlukan informasi platform dari host serta kompatibilitas driver. [Pemilih instalasi resmi PyTorch](https://pytorch.org/get-started/locally/)

```bash
uname -srm
nvidia-smi
python3 --version
remote_project='<ABS_REMOTE_PROJECT_PATH>'
mkdir -p "$remote_project"
exit
```

Kembali ke terminal lokal. Gunakan nilai `remote_project` yang sama. Manifest mengirim paket Python, YAML, CLI training dan pemeriksaan, immutable manifest, dan seluruh direktori processed yang berisi motion, label, provenance, split manifest serta statistik normalisasi. Array sumber, aset robot, cache Python, checkpoint lama, dan virtual environment berada di luar manifest. [Manifest transfer](training_transfer_files.txt) · [SHA-256 data transfer](training_data.sha256)

```bash
cd ~/Programming/TKU/motion_diffusion
remote_project='<ABS_REMOTE_PROJECT_PATH>'
sha256sum -c --quiet docs/training_data.sha256
rsync -ar --relative --protect-args --files-from=docs/training_transfer_files.txt \
  --exclude='__pycache__/' --exclude='*.pyc' \
  ./ "$remote_ssh:$remote_project/"
ssh "$remote_ssh"
```

Pada host, ganti `<PYTHON_EXECUTABLE>`, `<TORCH_VERSION>`, dan `<CUDA_WHEEL_INDEX_URL>` berdasarkan platform, Python, dan driver aktual. Ambil URL index CUDA dari pemilih resmi dan pin versi PyTorch yang tersedia di index tersebut. Paket proyek selain PyTorch berasal dari `requirements.txt`. Dependensi MuJoCo dipasang karena diimpor modul data, sementara training berjalan headless. [Pemilih instalasi resmi PyTorch](https://pytorch.org/get-started/locally/)

```bash
remote_project='<ABS_REMOTE_PROJECT_PATH>'
cd "$remote_project"
sha256sum -c --quiet docs/training_data.sha256

python_bin='<PYTHON_EXECUTABLE>'
torch_version='<TORCH_VERSION>'
torch_index='<CUDA_WHEEL_INDEX_URL>'
"$python_bin" -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install "torch==$torch_version" --index-url "$torch_index"
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check

export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/check_training_environment.py --device cuda
```

Harapan D adalah checksum cocok, `pip check` bersih, dan probe mencetak `"status": "PASS"` dengan CUDA tersedia serta prediksi FP32 `[1, 60, 36]`. Simpan fingerprint dari probe untuk dicocokkan dengan ringkasan run. Jika GPU atau CUDA gagal terdeteksi, gunakan output `nvidia-smi` dan probe untuk memeriksa akses GPU, driver, interpreter aktif, serta wheel yang dipilih. Jika checksum berbeda, transfer kembali input yang terdaftar sebelum smoke test.

## E. GPU smoke test

Dari root proyek GPU dengan `.venv-gpu` aktif, jalankan mode smoke. Setelah itu baca ringkasan dan cocokkan kembali SHA-256.

```bash
python scripts/train_mlp.py --device cuda --epochs 2 --run-id gpu_smoke --smoke
python -m json.tool results/training/mlp_ddpm/v0.1/gpu_smoke/summary.json
sha256sum -c --quiet docs/training_data.sha256
```

Harapan E adalah `status=completed`, `smoke_checkpoints=verified`, `global_step=16`, loss finite, fingerprint sama, serta `best.pt`, `last.pt`, dan event TensorBoard tersedia. Jika gagal, simpan output dan ringkasan run untuk diagnosis sebelum menjalankan baseline. Gunakan run ID baru untuk percobaan smoke baru.

## F. Baseline dan resume

Gunakan terminal yang tetap aktif sesuai kebijakan host. Baseline menginisialisasi model baru, menjalankan 500 epoch, dan memakai sampler balanced, seed 42, validation seed 1234, serta batch 64. Evaluasi epoch 0 menetapkan baseline awal.

```bash
python scripts/train_mlp.py --device cuda --epochs 500 --run-id mlp_baseline_seed42
python -m json.tool results/training/mlp_ddpm/v0.1/mlp_baseline_seed42/summary.json
sha256sum -c --quiet docs/training_data.sha256
```

Harapan F adalah 460 draw dan 8 update per epoch, 344 window validation, 4.000 update total, `status=completed`, dan fingerprint yang sama. `best.pt` dipilih dengan macro validation epsilon MSE. `last.pt` mencatat epoch terakhir dan `epoch_0050.pt` hingga `epoch_0500.pt` adalah arsip periodik. Keberhasilan eksekusi memakai kelengkapan data, loss finite, langkah optimizer, dan artefak.

Jika eksekusi terputus, jalankan perintah ini pada host dengan konfigurasi dan input yang sama. Opsi `--epochs` adalah target total. `last.pt` menjadi sumber epoch terakhir yang telah disimpan. Checkpoint memuat state Python dan NumPy. Gunakan hanya checkpoint lokal dari run sendiri yang Anda percayai. [Dokumentasi pemuatan checkpoint PyTorch](https://docs.pytorch.org/docs/2.15/generated/torch.load.html)

```bash
python scripts/train_mlp.py --device cuda --epochs 500 \
  --resume results/training/mlp_ddpm/v0.1/mlp_baseline_seed42/checkpoints/last.pt
```

Pipeline menolak perubahan model, input, optimizer, atau konfigurasi sampling. Resume paling dapat direproduksi pada GPU dan versi perangkat lunak yang sama. Reproduksibilitas numerik lintas arsitektur atau versi PyTorch dapat berbeda. [Catatan reproduksibilitas PyTorch](https://docs.pytorch.org/docs/2.15/notes/randomness.html)

## G. TensorBoard dan pengambilan hasil

Pada host, dari root proyek dan environment GPU aktif, jalankan TensorBoard dengan bind loopback. Pada terminal lokal terpisah, isi `remote_ssh` yang sama dan buat SSH tunnel.

```bash
# Host GPU
tensorboard --logdir results/training/mlp_ddpm/v0.1/mlp_baseline_seed42/tensorboard \
  --host 127.0.0.1 --port 6006
```

```bash
# Komputer lokal
remote_ssh='<USERNAME>@<HOSTNAME>'
ssh -N -L 6006:127.0.0.1:6006 "$remote_ssh"
```

Buka `http://127.0.0.1:6006`. Panel mencakup loss train, keseluruhan validation, per kelas, macro validation, learning rate, gradient norm sebelum clipping, dan durasi epoch. Jika port lokal terpakai, pilih port lokal lain pada sisi kiri `-L`.

Sesudah run selesai, ambil seluruh artefak ke direktori lokal baru. Pastikan `remote_project` menunjuk direktori yang sama dengan tahap D.

```bash
cd ~/Programming/TKU/motion_diffusion
remote_ssh='<USERNAME>@<HOSTNAME>'
remote_project='<ABS_REMOTE_PROJECT_PATH>'
local_run='results/training/mlp_ddpm/v0.1/remote_mlp_baseline_seed42'
mkdir "$local_run" &&
rsync -a --protect-args --partial \
  "$remote_ssh:$remote_project/results/training/mlp_ddpm/v0.1/mlp_baseline_seed42/" "$local_run/"
python -m json.tool "$local_run/summary.json"
```

Jika transfer terputus setelah folder dibuat, ulangi `rsync` saja untuk folder pengambilan run yang sama. Ringkasan lokal harus menunjukkan 500 epoch dan 4.000 langkah. Cocokkan fingerprint dengan hasil probe GPU dan pastikan kedua checkpoint utama tersedia.
