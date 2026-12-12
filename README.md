# Digital Twin Kebocoran Pipa Transmisi Gas Alam

**Model first-principle + machine learning untuk deteksi, lokalisasi, dan estimasi ukuran kebocoran, serta analisis konsekuensinya (jet fire dan dispersi gas)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/romyirvan/pipeline-leak-digital-twin/blob/main/notebooks/Pipeline_Leak_Digital_Twin.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> Tugas Pengganti UAS: *Data Analytics in Process Safety*
> Departemen Teknik Kimia, Fakultas Teknik, Universitas Indonesia
> **Nama / NPM:** Romy Irvan Prasetyo / 2506668500

---

## Ringkasan

Kebocoran pipa gas bertekanan tinggi dapat memicu **jet fire**, **flash fire**, atau **ledakan awan uap**. Data kebocoran nyata sangat langka, jadi proyek ini membangun **digital twin** pipa gas 24 inci sepanjang 100 km yang menggabungkan dua pendekatan:

| Pendekatan | Isi |
|---|---|
| **First-principle** | Faktor *Z* gas nyata (Papay), *General Flow Equation* + Swamee–Jain, laju bocor orifice *choked*/sub-sonik, *real-gas pseudo-pressure*, model **transien** (*method of lines*) dengan *line-pack* |
| **Machine learning** | *Supervised* (Logistic Regression, Random Forest, Gradient Boosting, MLP *neural network*), *unsupervised* (PCA-SPE, Isolation Forest), *hyperparameter optimization*, *cross-validation*, *permutation importance* |
| **Process safety** | *Probability of Detection* (POD), CUSUM, kompensasi line-pack (prinsip CPM / API RP 1130), radiasi jet fire (API 521), probit fatalitas (Eisenberg), Gaussian plume (Pasquill–Gifford/Briggs), zona LFL |

Rantai analisis lengkapnya:
**data sensor → deteksi → lokalisasi → estimasi ukuran → zona bahaya**, yang diintegrasikan dalam fungsi `diagnose()`.

![Skema](figures/00_schematic.png)

## Hasil utama

| Aspek | Hasil |
|---|---|
| Verifikasi model analitik vs ODE numerik | galat maks **5,7 × 10⁻⁴ %**, neraca massa tertutup |
| Deteksi (HistGradientBoosting tuned + fitur fisika) | ROC-AUC test **0,89**, *false alarm* **< 1 %** |
| *Ablation*: fitur raw → fitur fisika | ROC-AUC Random Forest **0,77 → 0,89** |
| Batas deteksi andal (POD 90 %) | **≈ 14 mm** (≈ 2 % *throughput*); turun ke **≈ 7 mm** dengan flow meter 0,1 % |
| Lokalisasi, inversi **pseudo-pressure f-invariant** (metode baru) | median galat **2,6 km** (vs 9,5 km metode klasik) untuk d ≥ 10 mm |
| Lokalisasi, **hybrid** fisika + Random Forest | MAE terkecil **8,7 km** (d ≥ 10 mm) |
| Estimasi ukuran (fisika: imbalance + inversi orifice) | median galat laju bocor **3,4 %**, diameter **1,8 %** |
| Monitoring transien 48 jam | false alarm **5 → 0** dengan kompensasi line-pack; deteksi **1 jam** setelah bocor |
| Lokalisasi transien (digital twin terkalibrasi otomatis) | galat **2,5 km** |
| Konsekuensi bocor 20 mm (≈ 2,5 kg/s) | radius 12,5 kW/m² ≈ **11 m**; awan LFL (cuaca F) ≈ **150 m** |

<p align="center">
  <img src="figures/09_pod_curve.png" width="48%">
  <img src="figures/06_ablation_detection.png" width="48%">
</p>

![Monitoring transien](figures/13_transient_monitoring.png)

![Lokalisasi](figures/11_localization.png)

![Konsekuensi](figures/16_consequence.png)

## Metodologi

```mermaid
flowchart LR
    A[Model first-principle<br/>Z-factor, GFE, orifice] --> B[Verifikasi<br/>ODE + neraca massa]
    B --> C[Monte Carlo 8000 skenario<br/>+ noise sensor + ketidakpastian gesekan]
    C --> D[Fitur fisika<br/>residual, imbalance, kink, pseudo-pressure]
    D --> E[Deteksi<br/>supervised + unsupervised]
    D --> F[Lokalisasi<br/>fisika / ML / hybrid]
    D --> G[Estimasi ukuran]
    A --> H[Model transien 48 jam<br/>line-pack + CUSUM + kalibrasi twin]
    E & F & G & H --> I[Konsekuensi<br/>jet fire, Gaussian plume, probit]
    I --> J["diagnose(): sensor → keputusan → zona bahaya"]
```

**Persamaan inti**

* Aliran gas isotermal: $p_1^2-p_2^2 = \dfrac{f\,\bar Z R T\,G|G|\,L}{D M}$
* Pseudo-pressure: $\psi(p)=\int_0^p \dfrac{2p'}{Z}\,dp'$, sehingga $\psi_1-\psi_2=\dfrac{fRTG^2}{DM}L$ (linear terhadap $x$)
* Kebocoran *choked*: $\dot m = C_dA_h\sqrt{\gamma\rho p\left(\tfrac{2}{\gamma+1}\right)^{\frac{\gamma+1}{\gamma-1}}}$
* Model transien: $A\Delta x\,\dfrac{d\rho_i}{dt}=A(G_{i-1/2}-G_{i+1/2})-\dot m_{leak,i}$
* Radiasi jet fire: $q=\tau F_{rad}\dot m\,LHV/(4\pi R^2)$; probit: $Y=-14{,}9+2{,}56\ln(t\,q^{4/3}/10^4)$

Daftar isi notebook:

1. Latar belakang, rumusan masalah, dan studi kasus
2. Setup
3. Model first-principle dan verifikasinya
4. Dataset sintetis (Monte Carlo)
5. *Feature engineering* berbasis fisika
6. Deteksi kebocoran (supervised, unsupervised, POD, sensitivitas instrumen)
7. Lokalisasi kebocoran (fisika vs ML vs hybrid)
8. Estimasi ukuran kebocoran
9. Simulasi transien dan *real-time monitoring*
10. Analisis konsekuensi
11. `diagnose()` *end-to-end*
12. Kesimpulan, keterbatasan, dan saran
13. Referensi

## Struktur repositori

```
pipeline-leak-digital-twin/
├── README.md                              <- dokumentasi (halaman ini)
├── requirements.txt                       <- dependensi (semuanya sudah ada di Colab)
├── LICENSE
├── notebooks/
│   └── Pipeline_Leak_Digital_Twin.ipynb   <- notebook utama (self-contained, sudah berisi output)
├── src/
│   └── leak_physics.py                    <- modul model fisika & konsekuensi (sama dengan isi notebook)
├── data/
│   └── pipeline_leak_dataset.csv          <- contoh dataset sintetis 8000 skenario (dibangkitkan notebook)
└── figures/                               <- semua grafik hasil notebook
```

## Cara menjalankan

### Google Colab (disarankan)
1. Klik badge **Open in Colab** di atas, atau buka https://colab.research.google.com lalu pilih **File → Open notebook → GitHub** dan tempel URL repositori ini.
2. Pilih **Runtime → Run all**. Waktu eksekusinya sekitar 2–5 menit.

Notebook **tidak membutuhkan file eksternal**. Semua data dibangkitkan di dalam notebook dengan *seed* tetap (reproducible). Folder `figures/` dan `data/` dibuat otomatis di Colab.

### Lokal
```bash
git clone https://github.com/romyirvan/pipeline-leak-digital-twin.git
cd pipeline-leak-digital-twin
pip install -r requirements.txt
jupyter notebook notebooks/Pipeline_Leak_Digital_Twin.ipynb
```
Modul fisika juga bisa dipakai langsung:
```python
import sys; sys.path.append("src")
from leak_physics import solve_pipeline, leak_rate
r = solve_pipeline(70e5, 55.0, 288.0, x_leak=60e3, d_hole=0.02)   # bocor 20 mm di km 60
print(r["m_leak"], r["p_x"] / 1e5)
```

## Asumsi dan keterbatasan
* Gas = metana murni, aliran isotermal, pipa horizontal, energi kinetik diabaikan.
* Data latih berasal dari simulasi. Sebelum implementasi perlu validasi dengan data SCADA nyata.
* Model transien mengabaikan inersia (valid untuk transien lambat, tidak untuk *rupture*).
* Model konsekuensi bersifat *screening* (Gaussian plume konservatif untuk gas ringan).

## Referensi utama
* Menon, E. S. (2005). *Gas Pipeline Hydraulics*. CRC Press.
* Crowl, D. A., & Louvar, J. F. (2011). *Chemical Process Safety* (3rd ed.). Prentice Hall.
* CCPS (2000). *Guidelines for Chemical Process Quantitative Risk Analysis*. AIChE.
* API RP 521; API RP 1130.
* Osiadacz, A. J. (1987). *Simulation and Analysis of Gas Networks*.
* MacGregor & Kourti (1995); Liu dkk. (2008); Page (1954); Murvay & Silea (2012).

Daftar lengkap ada di bagian 13 notebook.

Inspirasi struktur proyek: [3DGasDispersionModel](https://github.com/riezqa/3DGasDispersionModel), [preHAZOP](https://github.com/TUDoAD/preHAZOP), [Hazop-Predict](https://github.com/Fardinmilani/Hazop-Predict), [fire](https://github.com/nesono/fire).

## Lisensi
MIT. Lihat [LICENSE](LICENSE).
