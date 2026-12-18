# HUMODIFF Lesson 4.10

Implementasi 4.10A dan 4.10B selesai, menunggu verifikasi manual. Semua eksperimen baru memakai Dataset V0.1, `local_pose_36`, horizon 60, stride 15, 30 FPS, dan label Walk=0, Jump=1, Run=2. Training dan evaluasi memakai split yang sudah ada dengan 460 window train dan 344 window validasi.

## Temuan dari arsip

| Metrik | MLP 512 | MLP 2048 | MLP 4096 | Validasi asli |
|---|---:|---:|---:|---:|
| Validation macro epsilon MSE | 0,8743 | 0,5210 | 0,3274 | — |
| Median RMS trajectory ternormalisasi | 201,14 | 129,45 | 46,27 | 1,10 |
| Median perpindahan root XY, m | 157,79 | 253,79 | 120,43 | 2,30 |
| Nilai joint melewati limit | 96,75% | 94,54% | 90,03% | 0% |

Arsip sampling memakai fingerprint processed dataset yang sama. Rank 512/2160 pada MLP 512 membatasi arah koreksi noise. MLP 4096 mencapai rank 2160/2160, tetapi rank hanya menyatakan kapasitas arah output. Rank penuh tidak menjamin prediksi akurat pada input yang muncul selama denoising. Seed 43 dan 46 memberi enam trajectory dengan RMS sekitar \(10^9\)–\(10^{31}\). Pada \(t=1000\), macro epsilon MSE MLP 4096 adalah 0,1334 dibanding 0,00004337 untuk prediktor \(x_t\) pada input yang sama. Audit identitas, scheduler, dan decode arsip serta oracle reconstruction menyelesaikan pemeriksaannya. [Evaluasi MLP 512](../results/evaluation/mlp_ddpm/v0.1/baseline_epoch495/failure_analysis/failure_analysis.md) · [Evaluasi MLP 4096](../results/evaluation/mlp_ddpm/v0.1/mlp_4096/failure_analysis/failure_analysis.md)

## Kontrol analitis dan residual MLP

Oracle reconstruction memakai gerakan bersih yang diketahui untuk mendapatkan epsilon yang konsisten dengan state pada setiap langkah. Pemeriksaan ini menguji scheduler secara terpisah. Kontrol analitis memprediksi epsilon hanya dari \(x_t\) dan timestep, tanpa checkpoint, parameter, atau pengaruh label. Predictor MLP belajar dari dataset dan menerima label saat inference. Fingerprint, preprocessing, dan normalisasi tetap dibaca untuk memastikan kontrak dataset dan decode. Sampling kontrol analitis tidak memuat window bersih sebagai input.

Dengan asumsi \(x_0,\epsilon\sim\mathcal N(0,I)\) independen dan \(x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon\), berlaku \(\operatorname{Cov}(x_t)=I\) serta \(\operatorname{Cov}(\epsilon,x_t)=\sqrt{1-\bar\alpha_t}I\). Conditional mean Gaussian dan reverse mean yang dipakai adalah

\[
\hat\epsilon_a=\sqrt{1-\bar\alpha_t}\,x_t,qquad
\mu_t=\frac{x_t-\beta_t\hat\epsilon_a/\sqrt{1-\bar\alpha_t}}{\sqrt{\alpha_t}}
=\sqrt{\alpha_t}\,x_t.
\]

Scheduler menyediakan koefisien asli dan mempertahankan posterior variance \(\tilde\beta_t=\beta_t(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)\), dengan variance nol di \(t=1\). Karena \(\tilde\beta_t\le\beta_t\), kontrol tidak mempertahankan variance unit persis sepanjang reverse chain. Protokol memakai shape noise \((1,60,36)\), 1.000 reverse transitions, generator PyTorch per seed, dan urutan draw yang sama dengan baseline. Lima draw independen disalin ke tiga label untuk kompatibilitas evaluator. Output antarlabel dengan seed sama harus identik. Plot berlabel kelas memakai referensi asli per kelas, sedangkan trajectory analitis dan statistik reverse per seed dibagikan.

Pada residual MLP, output total adalah \(\hat\epsilon=\hat\epsilon_a+f_\theta(x_t,t,c)\). Cabang analitis bekerja pada semua 2.160 dimensi motion. Cabang yang belajar memakai arsitektur vanilla dengan input \(2160+128+64=2352\), hidden \([512,512,512]\) beraktivasi SiLU, dan output 2.160 yang diubah kembali menjadi \((B,60,36)\). Jumlah parameter yang diharapkan 2.838.320. Layer linear terakhir residual diinisialisasi nol sebagai pilihan arsitektur khusus sehingga epoch 0 identik dengan kontrol. Pada update awal, gradien dapat hanya mencapai layer terakhir karena bobot output nol. Layer awal dapat menerima gradien sesudah bobot output berubah.

Training tetap memakai \(\mathrm{MSE}(\hat\epsilon,\epsilon)\). Dengan mensubstitusi persamaan forward, target residual menjadi

\[
\epsilon-\sqrt{1-\bar\alpha_t}x_t
=\bar\alpha_t\epsilon-\sqrt{\bar\alpha_t(1-\bar\alpha_t)}x_0.
\]

Training dan inference mengambil koefisien dari scheduler yang juga melakukan transisi DDPM. Checkpoint baru menyimpan arsitektur serta konfigurasi difusi. Checkpoint tanpa tag arsitektur dibaca sebagai vanilla. Resume menolak varian yang berbeda, walaupun bentuk weight sama.

## Subruang dan batas kesimpulan

Untuk \(f_\theta=Wh+b\), rank variasi residual paling tinggi 512. Dengan \(P_\perp\) sebagai proyeksi ortogonal terhadap jangkauan \(W\), \(P_\perp Wh=0\). Recurrence di arah itu adalah

\[
P_\perp x_{t-1}
=\sqrt{\alpha_t}P_\perp x_t
-\frac{\beta_t}{\sqrt{\alpha_t(1-\bar\alpha_t)}}P_\perp b
+\sqrt{\tilde\beta_t}P_\perp z_t.
\]

Cabang analitis mengubah pengali state di luar span dari \(1/\sqrt{\alpha_t}\) menjadi \(\sqrt{\alpha_t}\). Arah di dalam span tetap dipengaruhi residual yang bergantung pada state. Karena itu stabilitas model residual masih perlu diuji. Evaluasi subruang menyimpan rank residual, proyeksi kontribusi analitis dan residual, serta energi trajectory. MSE dari forward-noised validation windows mengukur tugas berbeda dari stabilitas free-running reverse diffusion.

Hipotesis 4.10A adalah kontrol Gaussian menjaga skala state tetapi menghasilkan gerakan tanpa struktur temporal dan tanpa sensitivitas kelas. Hipotesis 4.10B adalah cabang analitis meredam pertumbuhan noise sambil menyisakan kapasitas residual untuk struktur gerak dan label. Prediksi ini perlu diuji menggunakan kelima seed, terutama 43 dan 46. RMS stabil, sensitivitas label, dan status `playback=True` masing-masing tidak membuktikan kesesuaian gerakan. MuJoCo di sini memutar pose secara kinematik. Dependensi seed mengurangi jumlah observasi independen dan lima seed belum cukup untuk menyimpulkan tingkat kegagalan populasi.

## Runbook manual A–R

Jalankan dari root proyek. Gunakan ID baru jika direktori keluaran sudah ada. Pertahankan jumlah thread, versi PyTorch, dan device untuk replay yang bisa dibandingkan bitwise.

### A. Aktifkan environment lokal

```bash
cd ~/Programming/TKU/motion_diffusion
source .venv/bin/activate
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
```

### B. Tes kontrol analitis

Periksa koefisien dan indeks scheduler, class independence, reproducibility, arsip, dan diagnostik kegagalan. Kasus CUDA berjalan jika tersedia.

```bash
python -m pytest -q tests/test_analytical_only.py
```

### C. Tes residual MLP

Periksa parameter, inisialisasi, loss, gradien, checkpoint, serta recurrence di luar span.

```bash
python -m pytest -q tests/test_analytical_skip.py
```

### D. Jalankan semua tes regresi

Periksa juga jalur vanilla dan tes Phase 1–4 sebelumnya.

```bash
python -m pytest -q
```

### E. Verifikasi input dan arsip lama

Manifest ini dibuat sebelum perubahan kode. Jalankan dari root lokal untuk memeriksa data, konfigurasi lama, checkpoint, dan artefak baseline.

```bash
sha256sum -c --quiet docs/lesson_4_10_protected.sha256
```

### F. Sampling kontrol analitis

Hasilnya adalah lima draw independen dan 15 entri berlabel, dengan `reused_from` pada sepuluh salinan.

```bash
python scripts/sample_mlp.py --analytical-only --device cpu \
  --class all --seeds 42 43 44 45 46 --run-id analytical_only
```

### G. Evaluasi kontrol analitis

Urutan ini menghitung metrik arsip, audit oracle dan decode, trace lengkap lima seed, evaluasi timestep pada noise bank yang sama, dan cek kesamaan antarlabel. `classes` memeriksa kesamaan bitwise pada arsip. Tiga label pada trace menampilkan referensi berbeda walau state kontrol sama.

```bash
for stage in baseline audit trace timesteps predictors classes; do
  python scripts/evaluate_mlp_baseline.py --config configs/evaluation_lesson_4_10.yaml \
    --sampling-run analytical_only --run-id analytical_only "$stage" || break
done
```

### H. Inspeksi residual dan epoch 0

Jalankan validasi CPU dengan noise bank training tanpa optimizer update. Periksa 2.838.320 parameter, residual nol, dan macro MSE identik dengan kontrol pada input yang sama.

```bash
python scripts/inspect_model.py --epoch-zero configs/model_analytical_skip.yaml
```

### I. Smoke training CPU

Jalankan dua epoch dengan checkpoint dan TensorBoard di run terpisah. Harapannya 16 update dan `smoke_checkpoints=verified`.

```bash
python scripts/train_mlp.py --model-config configs/model_analytical_skip.yaml \
  --device cpu --epochs 2 --run-id analytical_skip_cpu_smoke --smoke
python -m json.tool results/training/mlp_ddpm/v0.1/analytical_skip_cpu_smoke/summary.json
```

### J. Siapkan file untuk remote GPU

Contoh ini memakai host `fauzan@teng` dan environment yang sebelumnya dipakai di `~/project/motion_diffusion-g1_unitree/.venv-gpu`. Transfer ke direktori percobaan sendiri. Manifest transfer yang sudah ada menyertakan `configs/`, kode training dan processed dataset. Perintah probe di host mencocokkan fingerprint dan CUDA.

```bash
remote_ssh=fauzan@teng
remote_project=/home/fauzan/project/humodiff-lesson410
sha256sum -c --quiet docs/training_data.sha256
ssh "$remote_ssh" 'mkdir -p /home/fauzan/project/humodiff-lesson410'
rsync -ar --relative --protect-args --files-from=docs/training_transfer_files.txt \
  --exclude='__pycache__/' --exclude='*.pyc' ./ "$remote_ssh:$remote_project/"
ssh "$remote_ssh"
```

Di host GPU, persiapkan shell untuk langkah K dan L.

```bash
cd /home/fauzan/project/humodiff-lesson410
source /home/fauzan/project/motion_diffusion-g1_unitree/.venv-gpu/bin/activate
export PYTHONPATH="$PWD"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
sha256sum -c --quiet docs/training_data.sha256
nvidia-smi
python scripts/check_training_environment.py --device cuda
```

### K. Training utama 500 epoch di GPU

Gunakan konfigurasi training default yang sama dengan MLP 512. Batch 64, sampling balanced, seed 42, validation seed 1234, AdamW FP32, dan delapan update per epoch memberi target 4.000 update. `best.pt` dipilih dengan macro validation epsilon MSE.

```bash
python scripts/train_mlp.py --model-config configs/model_analytical_skip.yaml \
  --device cuda --epochs 500 --run-id analytical_skip_512_seed42
python -m json.tool results/training/mlp_ddpm/v0.1/analytical_skip_512_seed42/summary.json
```

### L. Opsional, training 1000 epoch terpisah di GPU

Run ini memberi kontrol budget 8.000 update untuk perbandingan dengan MLP 4096. Jalankan dari shell GPU yang sama bila diinginkan.

```bash
python scripts/train_mlp.py --model-config configs/model_analytical_skip.yaml \
  --device cuda --epochs 1000 --run-id analytical_skip_512_e1000_seed42
exit
```

Jika melewati L, gunakan `exit` untuk kembali ke terminal lokal.

### M. Ambil checkpoint dan log training ke mesin lokal

Ambil `best.pt`, konfigurasi, ringkasan, metrik, environment, dan TensorBoard. Direktori tujuan baru melindungi run lokal lain. Checkpoint resume dan arsip periodik tetap tersedia di host GPU. Gunakan variabel `residual_run` yang sama pada N–Q, atau ganti ke ID 1000 epoch untuk mengevaluasi run opsional secara terpisah.

```bash
remote_ssh=fauzan@teng
remote_project=/home/fauzan/project/humodiff-lesson410
residual_run=analytical_skip_512_seed42
train_dir="results/training/mlp_ddpm/v0.1/$residual_run"
mkdir "$train_dir" &&
  rsync -ar --protect-args --include='/checkpoints/' --include='/checkpoints/best.pt' \
    --include='/tensorboard/***' --include='/*.json' --exclude='*' \
    "$remote_ssh:$remote_project/$train_dir/" "$train_dir/"
python -m json.tool "$train_dir/summary.json"
```

### N. Generate 15 trajectory residual MLP

Gunakan best checkpoint dengan seed dan urutan noise yang sama. Jika suatu trajectory gagal secara numerik, CLI menyelesaikan pencatatan sampel lain, menyimpan status per sampel, lalu mengembalikan kode keluar nonnol.

```bash
python scripts/sample_mlp.py --checkpoint "$train_dir/checkpoints/best.pt" \
  --device cpu --class all --seeds 42 43 44 45 46 --run-id "$residual_run"
```

### O. Evaluasi residual MLP

`trace` menyimpan RMS dan maximum absolute value per timestep untuk state, cabang analitis, residual, epsilon total, estimasi gerakan bersih, dan update. Threshold pertama dicatat terpisah dari waktu kegagalan numerik. `classes` membandingkan label pada input yang sama serta reverse trajectory dengan seed yang sama. `subspace` membaca trace dan menyimpan rank residual serta proyeksi kedua cabang. Semua stage membaca epoch dari arsip sampling.

```bash
for stage in baseline audit trace timesteps predictors classes subspace consolidate; do
  python scripts/evaluate_mlp_baseline.py --config configs/evaluation_lesson_4_10.yaml \
    --sampling-run "$residual_run" --run-id "$residual_run" "$stage" || break
done
```

Threshold trace default adalah 10, 100, dan 1.000 pada skala ternormalisasi. Untuk varian threshold, pilih ID evaluasi baru, buat stage `baseline` pada ID tersebut, lalu jalankan `trace --divergence-thresholds 10 100 1000` dengan opsi global yang sama. Simpan kegagalan yang tercatat, termasuk trace parsial. Setelah memeriksa sebabnya, stage independen seperti `timesteps` dan `classes` bisa dijalankan terpisah.

### P. Buat laporan pembanding

Laporan membaca hasil yang sudah tersimpan. Nilai kosong berarti metrik belum tersedia. Contohnya, jika analisis timestep MLP 2048 belum tersimpan, `macro_epsilon_mse_t1000` dibiarkan kosong. Opsi `--divergence-rms` menetapkan threshold RMS **akhir** untuk kolom jumlah trajectory divergence. Waktu pertama melampaui threshold tersedia pada trace. Gunakan ID pembanding lain jika ingin membandingkan run 1.000 epoch.

```bash
python scripts/compare_lesson_410.py --run-id lesson_4_10_comparison \
  --residual-run "$residual_run" --divergence-rms 1000
```

### Q. Playback MuJoCo

Periksa daftar dan warnings. Bandingkan Walk, Jump, dan Run di bawah seed yang sama, termasuk 43 dan 46 bila pose layak ditinjau. Playback menampilkan pose, sedangkan bukti tracking dan dinamika memerlukan eksperimen berbeda.

```bash
python scripts/playback_generated.py --run-id "$residual_run" --list
for activity in walk jump run; do
  python scripts/playback_generated.py --run-id "$residual_run" \
    --class "$activity" --seed 42 --speed 0.5
done
```

### R. Verifikasi akhir

Pastikan seluruh input, konfigurasi lama, dan hasil yang dicatat pada awal lesson masih cocok.

```bash
sha256sum -c --quiet docs/lesson_4_10_protected.sha256
```

## Direktori hasil

- Training residual, termasuk `metrics.json` dengan blok `analytical_skip`, checkpoint beridentitas arsitektur, dan TensorBoard berada di `results/training/mlp_ddpm/v0.1/<run>/`.
- Arsip kontrol dan residual berada di `results/sampling/mlp_ddpm/v0.1/analytical_only/` dan `results/sampling/mlp_ddpm/v0.1/<run>/`.
- Evaluasi berada di `results/evaluation/mlp_ddpm/v0.1/<run>/` dengan stage `baseline/`, `audit/`, `denoising/`, `timestep_analysis/`, `predictor_comparison/`, dan `class_sensitivity/`. Run learned juga menyimpan `subspace_analysis/` dan `failure_analysis/`.
- Laporan gabungan berada di `results/evaluation/mlp_ddpm/v0.1/lesson_4_10_comparison/comparison/` dalam JSON dan CSV. Judul plot baru memakai identitas eksperimen dan epoch dari metadata.
