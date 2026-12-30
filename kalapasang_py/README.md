# kalapasang_py

EWS rob (SFINCS + batas hibrid FES2022b / STOFS / CMEMS + angin GFS/ERA5), versi script per tahap.
Isinya sama dengan `kalapasang`, cuma alurnya dibikin kayak notebook: satu file satu tahap, jalan berurutan.

## Disiapin terpisah (gak ikut repo)

Repo ini cuma kode dan setelan. Sebelum jalan, taruh tiga folder ini di dalam `kalapasang_py/`:

- `data_static/` (±24 MB: potongan DEM, domain, titik batas, FES2022b, acuan CMEMS, statistik pasut). Minta ke
  pemilik repo, gak dibagi publik karena lisensi FES2022b.
- `base_model/` model dasar per lokasi: `python tools/build_base_model.py --location <lokasi>` (butuh `data_static/`).
- `sfincs_exe/` SFINCS v2.4.0 Windows dari Deltares.

Path data global di `config/data_catalog_global.yml` (`Z:\...`) dan `FES_GLOBAL` di `tools/new_location.py` cuma
dipakai pas bikin lokasi baru; sesuaikan dengan komputer masing-masing. CMEMS perlu `copernicusmarine login`.

## Urutan

| file | isi | hasil |
|---|---|---|
| `01_download.py` | bikin folder run, unduh STOFS swl, CMEMS zos, angin | `data/stofs_swl.nc`, `cmems_zos.nc`, `angin.nc` |
| `02_boundary.py` | pasut FES2022b + STOFS high-pass + CMEMS low-pass (36 j) | `data/batas_hibrid.nc`, `hasil/komponen_batas.png` |
| `03_setup_model.py` | salin model dasar, isi waktu, batas, angin, muka air awal (notebook 11/01) | `model/` |
| `04_run_model.py` | jalankan SFINCS (notebook 11/02) | `model/sfincs_his.nc`, `sfincs_map.nc` |
| `05_postprocess.py` | grafik, ambang, peta genangan, durasi genangan, status peringatan | `hasil/peringatan.json` dan lainnya |
| `runmodel.py` | **wrapper**: region geojson + jam mulai + durasi, jalanin 01 sampai 05 | `EWS/<lokasi>/<YYYYMMDD_HH>/`, `EWS/<lokasi>/runs.csv` |
| `loop_forecast.py` | loop operasional tiap siklus STOFS baru sampai dihentikan (`loop_forecast.bat`, `stop_loop.bat`) | `EWS/loop_log.txt` |

Semua waktu UTC (WIB = UTC + 7).

## Wrapper runmodel

```python
from runmodel import runmodel, runmodel_loop
info = runmodel("examples/jakarta_utara.geojson", "2026-12-22 00:00", 72)
info["status"], info["folder"]
table = runmodel_loop("examples/semarang_pantai.geojson", ["2026-12-16 00:00", "2026-12-17 00:00"], 72, replay=True)
```

```powershell
python runmodel.py --region examples/semarang_pantai.geojson --start "2026-12-22 00:00" --duration 72
python runmodel.py --region area_baru.geojson --name cirebon --msl 1.05     # lokasi baru, dibangun sekali
```

Contoh lengkap: `examples/demo_runmodel.ipynb`.

- `region`: area yang mau dilihat. Bisa file geojson/shp (CRS bebas), bbox `[lon_min, lat_min, lon_max, lat_max]`,
  poligon shapely, GeoDataFrame, GeoJSON dict, atau nama lokasi (`jakarta`). Titik (Point dengan properti `name`)
  di geojson yang sama dipakai jadi titik pantau kalau lokasinya baru.
- Kalau poligonnya masuk ke domain model dasar yang ada, model itu dipakai. Kalau gak, lokasi baru dibangun dulu
  (`tools/new_location.py`: potong DEM/GEBCO/WorldCover, FES, CMEMS acuan, model dasar quadtree, titik batas);
  perlu `name` dan `msl` (MSL stasiun pasut setempat dalam m EGM2008).
- `start` UTC, kosong = siklus STOFS terakhir. `duration` jam setelah start (default 72).
  `replay=True` buat hari lampau: STOFS forecast siklus itu + GFS run itu (arsip GFS ada sejak ~Mei 2026).
- Status: `sukses`, `sukses dengan catatan` (ada data yang gak nyampe ujung periode, alasannya di `info["catatan"]`) atau
  `gagal` (alasannya di `info["error"]`). `runmodel` gak pernah bikin error, jadi aman di dalam loop.
- Run yang udah sukses dengan jam mulai, durasi, mode dan region yang sama gak diulang (`rerun=True` / `--rerun`).
- Satu lokasi cuma boleh satu run dalam satu waktu (`EWS/<lokasi>/.running.lock`); run kedua langsung `gagal`
  dengan pesan jelas. Kunci dari proses yang udah mati dibersihin otomatis.
- `EWS/<lokasi>/runs.csv` satu baris per run (mode, region, status, level peringatan, muka air maks, luas genangan
  total dan di dalam region, menit, catatan). File ini dibangun ulang dari `info_run.json` tiap run, jadi kalau
  lagi kebuka di Excel dan gagal ketulis, run berikutnya ngebenerin. Run yang putus di tengah jalan (mati lampu,
  jendela ditutup) ketandai `terputus`.
- SFINCS dihentikan kalau lebih dari `model.max_minutes` (default 240) atau hasilnya meledak/NaN.

Isi folder run: `info_run.json` (ringkasan + status), `log.txt`, `region.geojson`, `data/` (unduhan + batas
hibrid), `model/` (input/output SFINCS), `hasil/` (lihat di bawah). Satu run makan ±120 MB (Semarang) sampai
±160 MB (Jakarta).

## Hasil buat web

- `hasil/peringatan.json` **satu-satunya sumber status**. `peringatan.txt`, `info_run.json` (`peringatan`,
  `genangan`) dan `runs.csv` diturunkan dari sini, jadi kalau `05_postprocess.py --run ...` dijalankan ulang
  semuanya ikut baru. `EWS/<lokasi>/terbaru.json` nunjuk ke run operasional sukses yang paling baru.
- Isi `peringatan.json` (`versi_skema` 2): `status`, `arti_status`, `alasan`, `t0_utc`, `t0_WIB`, `sampai_WIB`,
  `mode`, `titik` (per titik: status, maks, jam puncak WIB, batas waspada/siaga/awas, daratan acuan, sumber batas,
  jam mulai lewat tiap batas, jam di atas waspada), `genangan`, `aturan`, `catatan_data`, `sumber_data`, `file`.
  Nilai kosong ditulis `null`, bukan NaN.
- Level per titik (muka air puncak setelah t0 dibanding `warning.points` di `config/<lokasi>.yml`, m MSL):

  | level | aturan | arti |
  |---|---|---|
  | NORMAL | di bawah `waspada` | muka air di bawah daratan, tidak ada genangan |
  | WASPADA | >= `waspada` (daratan - 10 cm) | muka air sejajar daratan, berpotensi rob |
  | SIAGA | >= `siaga` (daratan + 10 cm) | muka air diprakirakan melebihi daratan |
  | AWAS | >= `awas`, atau genangan darat di atas HAT >= `awas_area_km2` | rob tinggi |

  Status lokasi = level tertinggi. Ambangnya **sementara** (dari kejadian rob nyata, rinciannya di
  `kalapasang_evaluasi/ambang_rob`) sampai disetujui mentor/instansi. Kalau `warning.points` kosong, dipakai
  statistik pasut FES2022b (`data_static/statistik_pasut_<lokasi>.csv`: waspada P95 pasang harian, siaga HAT,
  tanpa awas).
- Peta (periode setelah t0, DEM subgrid 25 m, kedalaman > `min_depth_m` 5 cm, di darat: bukan poligon laut, bukan
  air/rawa/mangrove WorldCover):
  - `genangan_maks.tif` kedalaman maks di darat di atas HAT (yang dihitung buat AWAS)
  - `genangan_rendah.tif` kedalaman maks di daerah rendah di bawah HAT, lapisan terpisah (oranye di peta);
    sebagian besar aslinya terlindung tanggul/pompa yang belum ada di model
  - `durasi_genangan.tif` band 1 jam tergenang terlama tanpa putus (dari `sfincs_map.nc` per jam), band 2 = 1
    kalau masih tergenang di akhir run (durasinya kepotong), band 3 = 1 piksel yang basah terus sepanjang run
    (kolam, cekungan, air yang udah ada sebelum t0); piksel band 3 gak dihitung di semua peta genangan
  - `peta_genangan.png`, `deret_waktu_titik.png`, `muka_air_titik.csv`, `ringkasan_puncak.csv`, `threshold_titik.csv`

## Cara jalan

```powershell
conda activate kalapasang
python runmodel.py                                   # semua lokasi, siklus STOFS terakhir, 72 jam
python runmodel.py --region jakarta --start "2026-12-22 00:00" --duration 72
python runmodel.py --region semarang --setup-only    # berhenti setelah setup (cek input)
python runmodel.py --region semarang --start "2026-12-16 00:00" --replay   # hari lampau pakai arsip forecast
```

Atau dobel klik `runmodel.bat` (semua lokasi). Opsi `--delete-old` hapus run lebih lama dari `cleanup.keep_days`.

## Loop operasional

Dobel klik `loop_forecast.bat`: semua lokasi dijalankan tiap ada siklus STOFS baru (tiap 6 jam, dicek tiap
30 menit), terus sampai dihentikan. Sehari sekali: `.\loop_forecast.bat --every-hours 24`.

- Berhenti: dobel klik `stop_loop.bat` (run yang lagi jalan diselesaikan dulu), atau tutup jendela
  "EWS rob loop" (langsung berhenti, run yang lagi jalan jadi `dibatalkan`/`terputus`).
- Cuma satu run sekali jalan di satu komputer; kalau ada run lain (misalnya replay manual), loop nunggu.
  Loop kedua gak bisa jalan barengan (`EWS/.loop.lock`).
- Lokasi yang gagal dicoba lagi di cek berikutnya (maks 2 kali per siklus), abis itu lanjut ke siklus baru.
- Laptop sleep: semua ikut berhenti dan lanjut lagi pas bangun; kalau tidurnya lebih dari `model.max_minutes`
  pas SFINCS jalan, run itu gagal dan loop lanjut ke siklus berikutnya. Laptop mati/restart: loop ikut mati,
  dobel klik `loop_forecast.bat` lagi; run yang kepotong ketandai `terputus`, kuncinya dibersihin otomatis.
- Satu siklus dua lokasi ±1 jam dan ±280 MB, jadi ±1,1 GB/hari. Run lama gak dihapus (kecuali `--delete-old`);
  loop berhenti sendiri kalau sisa disk < 5 GB.
- Log: `EWS/loop_log.txt` (satu baris per run), detail tiap run di `log.txt` folder run-nya.

Per tahap (misalnya mau cek satu tahap aja):

```powershell
python 01_download.py --location jakarta
python 02_boundary.py --run EWS/jakarta/20261219_12
python 03_setup_model.py --run EWS/jakarta/20261219_12
python 04_run_model.py --run EWS/jakarta/20261219_12
python 05_postprocess.py --run EWS/jakarta/20261219_12
```

Tiap tahap baca `info_run.json` di folder run dari tahap sebelumnya.

## Folder

- `config/` setelan lokasi (`jakarta.yml`, `semarang.yml`) dan katalog data hydromt
- `data_static/` data statis kecil (topobathy potongan, domain, titik batas, FES2022b, referensi CMEMS,
  statistik pasut per titik)
- `base_model/` model dasar quadtree per lokasi (gak masuk repo)
- `sfincs_exe/` SFINCS v2.4.0 (gak masuk repo)
- `tools/build_base_model.py` bangun model dasar lokasi (notebook 05_skema_murni/01)
- `tools/cleanup.py` hapus run dan cache lama
- `EWS/` hasil run dan cache unduhan (gak masuk repo)
- `tools/new_location.py` lokasi baru dari geojson (dipanggil otomatis oleh `runmodel`)
- `examples/` contoh region geojson (termasuk `cirebon.geojson` buat lokasi baru) dan notebook demo

Website dan evaluasi masih di `kalapasang` dan `kalapasang_evaluasi`.

## Catatan

- CMEMS perlu login `copernicusmarine login` sekali per komputer.
- Unduhan STOFS, CMEMS dan angin dicoba ulang kalau gagal (`download.retry` di config: `tries` 3x, jeda
  `wait_minutes` 5 menit, `timeout_minutes` 20 menit per percobaan; percobaan yang nyangkut lewat batas itu
  dimatiin dan dihitung gagal). Kalau **STOFS** tetap gagal setelah percobaan terakhir tapi CMEMS berhasil,
  run tetap lanjut memakai batas **FES2022b + anomali CMEMS tanpa filter**; kalau **angin** tetap gagal, run
  tetap lanjut **tanpa angin** — keduanya berstatus `sukses dengan catatan` (tercatat di `catatan_data`,
  `sumber_data`, `peringatan.txt`, dan `runs.csv`). Kalau **CMEMS** tetap gagal, run berhenti dengan status
  `gagal` (alasannya di `info["error"]`, `info["unduhan"]`, `log.txt` dan `runs.csv`).
- Tanggul belum ada di model, makanya daerah rendah di bawah HAT dipisah ke `genangan_rendah.tif`.
- `zsmax` SFINCS ditulis per 12 jam (`dtmaxout`), jadi spin-up gak ikut ke peta maksimum. Run lama (sebelum
  22 Des 2026) pakai `zs` per jam setelah t0 (`genangan.puncak_dari` di `peringatan.json`).
