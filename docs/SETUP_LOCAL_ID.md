# Setup lokal — channel YouTube bersama, akun AI masing-masing

Repo ini dipakai untuk channel **@dapetmomen**. Semua operator memilih channel yang sama
saat OAuth. Akun AI/Codex/Claude berbeda per laptop, mengikuti login CLI di laptop tersebut.

**Pilih satu laptop sebagai uploader aktif.** Database antrean dan penghitung upload masih
lokal, bukan database bersama antarlaptop. Jangan menjalankan autopilot pada dua laptop
sekaligus: batas 10 upload, deduplikasi episode, dan slot jadwal hanya dikoordinasikan dalam
satu workspace. Laptop lain tetap bisa memproses link, memberi rating, dan mengunduh klip
untuk diserahkan ke operator. Upload manual dari YouTube Studio juga memakai limit channel.
Jika berganti laptop uploader, hentikan server lama, pindahkan workspace antreannya secara
privat (bukan lewat Git), lalu lakukan login Google baru di laptop tujuan.

Repo GitHub ini **private**. Teman perlu diberi akses collaborator oleh pemilik repo dan
login GitHub pada laptopnya sebelum clone; akses YouTube tidak otomatis memberi akses repo.

## 1. Clone dan pasang kebutuhan

```sh
git clone https://github.com/Riandra4trend/ai-video-clipper.git
cd ai-video-clipper
```

Gunakan Python 3.12–3.14, uv, Node.js 22 atau lebih baru (atau Deno), serta FFmpeg yang
memiliki libass/subtitle filters dan libx264. Instalasi model pertama memerlukan internet,
ruang disk beberapa GB, dan waktu lebih lama. Video panjang di CPU bisa memakan waktu lama.

### macOS (Homebrew sudah terpasang)

```sh
brew install uv node ffmpeg-full
uv sync --frozen
export PATH="$(brew --prefix ffmpeg-full)/bin:$PATH"
cp examples/clipper.local.example.yaml clipper.local.yaml
```

Jalankan `export PATH` di terminal yang sama sebelum menjalankan studio, atau simpan path
`ffmpeg` dan `ffprobe` dari `brew --prefix ffmpeg-full` ke `tools` di config lokal.

### Windows (PowerShell)

Pasang Python 3.14 dari python.org, uv, Node.js LTS, dan FFmpeg. Buka PowerShell baru:

```powershell
winget install astral-sh.uv
winget install OpenJS.NodeJS.LTS
winget install Gyan.FFmpeg.Essentials
uv sync --frozen
Copy-Item examples/clipper.local.example.yaml clipper.local.yaml
```

Jika Smart App Control memblokir Python milik uv, buat venv dari Python python.org lebih dulu:

```powershell
uv venv --python "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe" .venv
uv sync --frozen
```

Opsional GPU NVIDIA: `uv sync --frozen --extra gpu`. Contoh config awal tetap CPU;
pilih device CUDA hanya jika driver dan GPU sesuai. Zona waktu WIB sudah didukung lewat tzdata.

### Linux (Ubuntu/Debian)

Pasang Git, Python yang sesuai, uv, Node.js, dan FFmpeg melalui sumber resmi/distro.
`sudo apt install ffmpeg` menyediakan FFmpeg pada Ubuntu/Debian; kemudian:

```sh
uv sync --frozen
cp examples/clipper.local.example.yaml clipper.local.yaml
```

## 2. Akun dan model AI di laptop teman

Install Codex CLI melalui petunjuk resmi: https://developers.openai.com/codex/cli/.
Jalankan `codex login` dengan akun teman tersebut. Jalankan `codex` di terminal untuk
memastikan login dan pilih model yang tersedia untuk akunnya. Studio memakai CLI lokal ini;
login ChatGPT di browser saja tidak otomatis menggantikan login CLI.

Config contoh menggunakan `reasoning.backend: codex` dan `model: null` (mengikuti default CLI).
Untuk memilih model secara eksplisit, isi `reasoning.codex.model` di `clipper.local.yaml`
dengan nama model yang tersedia pada akun teman. Kuota AI mengikuti akun/plan tersebut.
Jangan menyalin folder `.codex`, API key, atau kredensial AI dari laptop orang lain.

Alternatif Claude Code: install CLI resmi, jalankan `claude login`, lalu ubah config lokal:

```yaml
reasoning:
  backend: claude-code
  claude_code:
    executable: claude
    model: sonnet
```

Whisper untuk transkripsi berjalan lokal dan mengunduh model otomatis; ini berbeda dari model
editorial Codex/Claude. CPU memakai model small pada mode auto. Tidak ada jaminan model/plan
berbeda menghasilkan pilihan klip yang persis sama. Rating disimpan lokal, tidak melatih bobot AI.

## 3. Periksa dan jalankan

macOS/Linux:

```sh
uv run --frozen python -m clipper doctor
uv run --frozen python -m clipper serve
```

Windows juga bisa memakai perintah `uv run` di atas. Jika terkena Smart App Control, gunakan:

```powershell
.venv\Scripts\python.exe -m clipper doctor
.venv\Scripts\python.exe -m clipper serve
```

Buka http://127.0.0.1:8765. Coba link dengan opsi **Tes 5 menit** sebelum full video.
`doctor --probe` juga melakukan panggilan kecil ke AI dan memakai sebagian kuota.
`clipper.yaml` memuat default portabel; `clipper.local.yaml` diabaikan Git dan menimpa default.
Jika menggunakan `--config path.yaml`, file eksplisit itu digunakan tanpa overlay lokal.

## 4. Hubungkan channel @dapetmomen yang sama

1. Pemilik menyediakan file OAuth **Desktop app** dari Google Cloud project yang sama lewat
   saluran privat. Simpan di luar repo atau di workspace; jangan commit file itu.
2. Install client secara lokal (sesuaikan path):

   ```sh
   uv run --frozen python -m clipper youtube-setup "/path/ke/client_secret.json"
   ```

3. Jalankan studio, klik **Hubungkan @dapetmomen**, lalu pemilik/operator yang berwenang
   menyelesaikan login Google dan memilih **Dapet Momen**. Aplikasi menolak channel yang berbeda.
   Tidak perlu membagikan password Google atau menyalin token milik laptop lain.
4. Jika OAuth project berstatus Testing, akun Google yang dipakai harus masuk daftar Test users.
   Izin Testing untuk scope YouTube dapat kedaluwarsa setelah tujuh hari; login ulang jika perlu.
   Pengaturan produksi/verifikasi Google perlu diselesaikan pemilik untuk penggunaan jangka panjang.
5. Login tidak langsung mengaktifkan publikasi. **Hanya pada satu laptop uploader**, klik
   **Aktifkan autopilot**. Laptop lain membiarkan autopilot mati.

Client dan token tersimpan di `workspace/youtube/`, dengan izin file privat bila didukung OS.
`workspace/`, `.venv/`, config lokal, dan credential JSON tidak ikut clone. Repo tidak membawa
akses channel atau akun AI secara otomatis. Pemilik channel harus mengotorisasi tiap instalasi.

## 5. Upload dan penjadwalan

- Terbit **12.00, 16.00, 19.00 WIB**, maksimal tiga slot per tanggal. Jam ini jadwal eksperimen.
- Mengunggah paling banyak **10 sesi baru dalam 24 jam berjalan**, bukan reset tengah malam.
  Penghitung/reservasi tersimpan di SQLite; restart tidak meresetnya. Saat upgrade, upload lama
  tanpa timestamp dihitung secara konservatif untuk 24 jam pertama.
- Jika YouTube menolak pembuatan sesi dengan `uploadLimitExceeded`, antrean tetap tersimpan
  dan uploader jeda 24 jam. Rate-limit sementara dijeda satu jam. YouTube bisa menetapkan batas
  channel lebih rendah dari 10; pembatas aplikasi tidak menjamin seluruh 10 diterima.
- Menunggu kuota tidak membutuhkan render ulang. Slot yang sudah lewat digeser ke slot kosong
  berikutnya sebelum upload baru; video yang sudah dijadwalkan di YouTube tidak digeser.
- Gangguan saat transfer yang hasilnya tidak pasti diberi status `attention`. Periksa YouTube
  Studio sebelum mengulang agar tidak membuat duplikat. Sistem tidak mengulang upload ambigu.
- Keempat sumber: Kasih Paham Bro (Rockaroma), Grind Boys (Gofar Hilman), Naik Clas
  (Authenticity), ABG Siniar. Pemilihan episode dari 30 unggahan terbaru, panjang 20 menit–4 jam.
- Autopilot mengantrekan hanya klip vertikal yang lolos QA dari episode otomatis, termasuk hasil
  yang sudah jadi ketika kandidat lain belum selesai diverifikasi. Hasil manual lama tidak ikut.
- Akun YouTube sama, kuota upload channel juga sama, termasuk upload di luar aplikasi.

Batas YouTube: https://support.google.com/youtube/answer/10383400
OAuth desktop: https://developers.google.com/identity/protocols/oauth2/native-app

## 6. Menyalakan, berhenti, dan troubleshooting

Jalankan server hanya saat diperlukan; Ctrl+C menghentikannya. Tombol **Hentikan autopilot**
menjeda pekerjaan baru; video yang sudah tersimpan di YouTube tetap mengikuti jadwal.
Mac/server harus hidup untuk transkripsi, render, pencarian, dan upload. Layar boleh dikunci;
cegah sistem sleep saat dicas dan biarkan lid terbuka. Setelah semua video dijadwalkan,
YouTube menerbitkannya walaupun laptop mati. Belum ada daemon/start-on-boot.

- `File OAuth belum dikonfigurasi`: jalankan `youtube-setup`.
- Salah channel: ulangi login dan pilih Dapet Momen.
- Kuota AI habis: tunggu reset akun AI, lalu klik **Lanjutkan proses**; cache dipakai kembali.
- Caption tidak bisa dirender: cek `clipper doctor`, FFmpeg libass, dan path tools.
- Model tidak tersedia: pilih model yang akun AI tersebut boleh pakai di config lokal.
- Model lokal pertama sedang diunduh: jangan mengira ini kemacetan; cek log server.
- Tidak ada video baru diproses: cek antrean terjadwal; autopilot berhenti mencari saat stok
  sudah mencukupi. Ia mengecek sumber tiap enam jam ketika server aktif.
- Data pribadi tetap ada dalam workspace lokal. Jangan publish workspace, token, atau client JSON.

Pipeline transkripsi/render tidak cocok di Vercel Hobby atau Cloudflare Workers Free;
panduan ini untuk menjalankan di laptop, bukan deployment cloud.
