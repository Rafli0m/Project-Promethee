"""
Aplikasi SPK menggunakan metode PROMETHEE I (Partial Ranking)
Flask Backend + Algoritma PROMETHEE I dengan input dinamis dari form HTML
"""

from flask import Flask, render_template, request, session

app = Flask(__name__)
app.secret_key = 'spk-promethee-secret-2024'  # Wajib untuk Flask session
# Expose Python's enumerate() dan zip() ke Jinja2
app.jinja_env.globals.update(enumerate=enumerate, zip=zip)


# ============================================================
# HELPER
# ============================================================

def safe_float(value, default=0.0):
    """
    Konversi nilai form ke float dengan aman.
    Mendukung format lokal Indonesia (koma sebagai desimal, misal '0,2')
    maupun format internasional (titik, misal '0.2').
    """
    try:
        # Ganti koma desimal dengan titik sebelum konversi
        return float(str(value).replace(',', '.'))
    except (ValueError, TypeError):
        return default


# ============================================================
# FUNGSI PROMETHEE I
# ============================================================

def hitung_preferensi_usual(d):
    """
    Fungsi Preferensi Tipe 1 (Usual):
      P(d) = 1  jika d > 0   (a lebih baik dari b pada kriteria ini)
      P(d) = 0  jika d <= 0  (a tidak lebih baik atau sama dengan b)
    Parameter d sudah disesuaikan dengan jenis kriteria (benefit/cost).
    """
    return 1 if d > 0 else 0


def promethee_i(alternatif, matriks, jenis, bobot):
    """
    Menghitung PROMETHEE I (Partial Ranking).

    Parameter:
        alternatif : list nama alternatif, misal ['A1', 'A2', ...]
        matriks    : list of list nilai evaluasi [baris=alt, kolom=kriteria]
        jenis      : list 'benefit' atau 'cost' untuk setiap kriteria
        bobot      : list bobot tiap kriteria (harus Σ = 1 setelah normalisasi)

    Return:
        dict berisi semua data intermediate dan hasil partial ranking
    """
    n_alt  = len(alternatif)
    n_krit = len(jenis)

    # Normalisasi bobot agar Σ = 1
    total_bobot = sum(bobot)
    bobot_norm  = [w / total_bobot for w in bobot]

    # --------------------------------------------------------
    # LANGKAH 1: Hitung selisih evaluasi d(a,b) tiap kriteria
    #   - Benefit : d = nilai_a - nilai_b
    #   - Cost    : d = nilai_b - nilai_a  (dibalik agar positif = lebih baik)
    # --------------------------------------------------------
    # d[a][b][j] = selisih evaluasi a vs b pada kriteria j
    d = [[[0.0] * n_krit for _ in range(n_alt)] for _ in range(n_alt)]
    for a in range(n_alt):
        for b in range(n_alt):
            for j in range(n_krit):
                if jenis[j] == 'benefit':
                    d[a][b][j] = matriks[a][j] - matriks[b][j]
                else:  # cost
                    d[a][b][j] = matriks[b][j] - matriks[a][j]

    # --------------------------------------------------------
    # LANGKAH 2: Hitung Fungsi Preferensi P(a,b) per kriteria
    #   Menggunakan fungsi Usual (Tipe 1):
    #   P_j(a,b) = 1 jika d[a][b][j] > 0, else 0
    # --------------------------------------------------------
    P = [[[0.0] * n_krit for _ in range(n_alt)] for _ in range(n_alt)]
    for a in range(n_alt):
        for b in range(n_alt):
            for j in range(n_krit):
                P[a][b][j] = hitung_preferensi_usual(d[a][b][j])

    # --------------------------------------------------------
    # LANGKAH 3: Hitung Indeks Preferensi Multikriteria Pi(a,b)
    #   Pi(a,b) = Σ_j [ w_j * P_j(a,b) ]
    # --------------------------------------------------------
    Pi = [[0.0] * n_alt for _ in range(n_alt)]
    for a in range(n_alt):
        for b in range(n_alt):
            for j in range(n_krit):
                Pi[a][b] += bobot_norm[j] * P[a][b][j]

    # --------------------------------------------------------
    # LANGKAH 4: Hitung Leaving Flow (Phi+) dan Entering Flow (Phi-)
    #   Phi+(a) = [1/(n-1)] * Σ_{b≠a} Pi(a,b)   [seberapa a lebih baik]
    #   Phi-(a) = [1/(n-1)] * Σ_{b≠a} Pi(b,a)   [seberapa a lebih buruk]
    #   (PROMETHEE I: TIDAK menghitung Net Flow)
    # --------------------------------------------------------
    phi_plus  = [0.0] * n_alt  # Leaving Flow
    phi_minus = [0.0] * n_alt  # Entering Flow

    for a in range(n_alt):
        sum_leaving  = 0.0
        sum_entering = 0.0
        for b in range(n_alt):
            if a != b:
                sum_leaving  += Pi[a][b]
                sum_entering += Pi[b][a]
        phi_plus[a]  = sum_leaving  / (n_alt - 1)
        phi_minus[a] = sum_entering / (n_alt - 1)

    # --------------------------------------------------------
    # LANGKAH 5: Tentukan Partial Ranking PROMETHEE I
    #   Untuk setiap pasangan (a, b):
    #
    #   PREFERENCE (a lebih disukai dari b):
    #     (Phi+(a) > Phi+(b) AND Phi-(a) < Phi-(b))
    #     OR (Phi+(a) = Phi+(b) AND Phi-(a) < Phi-(b))
    #     OR (Phi+(a) > Phi+(b) AND Phi-(a) = Phi-(b))
    #
    #   INDIFFERENCE (a sama dengan b):
    #     Phi+(a) = Phi+(b) AND Phi-(a) = Phi-(b)
    #
    #   INCOMPARABILITY (tidak dapat dibandingkan):
    #     (Phi+(a) > Phi+(b) AND Phi-(a) > Phi-(b))
    #     OR (Phi+(a) < Phi+(b) AND Phi-(a) < Phi-(b))
    # --------------------------------------------------------
    EPSILON = 1e-9  # toleransi perbandingan float

    def is_equal(x, y):
        return abs(x - y) < EPSILON

    def is_greater(x, y):
        return x - y > EPSILON

    relasi = []  # list of dict: {a, b, hubungan, keterangan}

    for a in range(n_alt):
        for b in range(n_alt):
            if a >= b:
                continue  # hanya atas-diagonal untuk menghindari duplikasi

            pa_plus  = phi_plus[a];  pb_plus  = phi_plus[b]
            pa_minus = phi_minus[a]; pb_minus = phi_minus[b]

            # --- Periksa Indifference terlebih dahulu ---
            if is_equal(pa_plus, pb_plus) and is_equal(pa_minus, pb_minus):
                relasi.append({
                    'a': alternatif[a], 'b': alternatif[b],
                    'hubungan': 'Indifference',
                    'simbol':   '~',
                    'keterangan': f"Φ⁺ sama ({pa_plus:.4f}) dan Φ⁻ sama ({pa_minus:.4f})"
                })
                continue

            # --- Periksa Preference a > b ---
            pref_a_over_b = (
                (is_greater(pa_plus, pb_plus) and is_greater(pb_minus, pa_minus)) or
                (is_equal(pa_plus, pb_plus) and is_greater(pb_minus, pa_minus)) or
                (is_greater(pa_plus, pb_plus) and is_equal(pa_minus, pb_minus))
            )

            # --- Periksa Preference b > a ---
            pref_b_over_a = (
                (is_greater(pb_plus, pa_plus) and is_greater(pa_minus, pb_minus)) or
                (is_equal(pb_plus, pa_plus) and is_greater(pa_minus, pb_minus)) or
                (is_greater(pb_plus, pa_plus) and is_equal(pb_minus, pa_minus))
            )

            if pref_a_over_b:
                relasi.append({
                    'a': alternatif[a], 'b': alternatif[b],
                    'hubungan': 'Preference',
                    'simbol':   'P',
                    'keterangan': f"{alternatif[a]} lebih disukai dari {alternatif[b]}"
                })
            elif pref_b_over_a:
                relasi.append({
                    'a': alternatif[b], 'b': alternatif[a],
                    'hubungan': 'Preference',
                    'simbol':   'P',
                    'keterangan': f"{alternatif[b]} lebih disukai dari {alternatif[a]}"
                })
            else:
                # Sisa kondisi: Incomparable
                relasi.append({
                    'a': alternatif[a], 'b': alternatif[b],
                    'hubungan': 'Incomparability',
                    'simbol':   'R',
                    'keterangan': f"{alternatif[a]} dan {alternatif[b]} tidak dapat dibandingkan"
                })

    # --------------------------------------------------------
    # Kumpulkan data tabel Pi untuk ditampilkan
    # --------------------------------------------------------
    tabel_pi = []
    for a in range(n_alt):
        baris = []
        for b in range(n_alt):
            if a == b:
                baris.append('-')
            else:
                baris.append(round(Pi[a][b], 4))
        tabel_pi.append(baris)

    # Tabel flows
    tabel_flow = []
    for i in range(n_alt):
        phi_net_i = round(phi_plus[i] - phi_minus[i], 4)  # Net Flow = Phi+ - Phi-
        tabel_flow.append({
            'alternatif': alternatif[i],
            'phi_plus':   round(phi_plus[i], 4),
            'phi_minus':  round(phi_minus[i], 4),
            'phi_net':    phi_net_i,
        })
    # Urutkan berdasarkan Net Flow tertinggi (Rank 1 = Net Flow terbesar)
    tabel_flow_sorted = sorted(tabel_flow, key=lambda x: x['phi_net'], reverse=True)

    # --------------------------------------------------------
    # KESIMPULAN: pemenang, ranking lengkap, rekapitulasi relasi
    # --------------------------------------------------------
    pemenang = tabel_flow_sorted[0]  # alternatif dengan Net Flow tertinggi

    # Ranking lengkap dengan nomor urut
    ranking_list = []
    for rank, row in enumerate(tabel_flow_sorted, start=1):
        ranking_list.append({
            'rank':       rank,
            'alternatif': row['alternatif'],
            'phi_plus':   row['phi_plus'],
            'phi_minus':  row['phi_minus'],
            'phi_net':    row['phi_net'],
        })

    # Hitung jumlah tiap jenis relasi
    n_preference     = sum(1 for r in relasi if r['hubungan'] == 'Preference')
    n_indifference   = sum(1 for r in relasi if r['hubungan'] == 'Indifference')
    n_incomparable   = sum(1 for r in relasi if r['hubungan'] == 'Incomparability')

    kesimpulan = {
        'pemenang':       pemenang['alternatif'],
        'phi_net_terbaik': pemenang['phi_net'],
        'ranking_list':   ranking_list,
        'n_preference':   n_preference,
        'n_indifference': n_indifference,
        'n_incomparable': n_incomparable,
        'total_pasangan': n_preference + n_indifference + n_incomparable,
    }

    return {
        'alternatif':        alternatif,
        'n_krit':            n_krit,
        'matriks':           matriks,
        'jenis':             jenis,
        'bobot_norm':        [round(w, 4) for w in bobot_norm],
        'tabel_pi':          tabel_pi,
        'tabel_flow':        tabel_flow,
        'tabel_flow_sorted': tabel_flow_sorted,
        'relasi':            relasi,
        'kesimpulan':        kesimpulan,
    }


# ============================================================
# ROUTES
# ============================================================

@app.route('/', methods=['GET'])
def index():
    """Halaman utama: form input dinamis."""
    return render_template('index.html')


@app.route('/hasil', methods=['GET'])
def hasil():
    """Halaman ringkasan flow (bisa diakses langsung via URL jika session masih aktif)."""
    h = session.get('hasil')
    if h is None:
        return render_template('index.html', error="Sesi habis atau tidak ada data. Silakan hitung ulang.")
    return render_template('hasil.html', hasil=h)


@app.route('/hitung', methods=['POST'])
def hitung():
    """Terima data form, jalankan PROMETHEE I, tampilkan hasil."""
    try:
        # --- Baca jumlah alternatif & kriteria ---
        n_alt  = int(request.form['n_alt'])
        n_krit = int(request.form['n_krit'])

        # --- Baca nama alternatif ---
        alternatif = []
        for i in range(n_alt):
            nama = request.form.get(f'alt_{i}', f'A{i+1}').strip()
            alternatif.append(nama if nama else f'A{i+1}')

        # --- Baca nama kriteria, jenis, dan bobot ---
        nama_kriteria = []
        jenis  = []
        bobot  = []
        for j in range(n_krit):
            krit = request.form.get(f'krit_{j}', f'K{j+1}').strip()
            nama_kriteria.append(krit if krit else f'K{j+1}')
            jenis.append(request.form.get(f'jenis_{j}', 'benefit'))
            w = safe_float(request.form.get(f'bobot_{j}', '1'), default=1.0)
            bobot.append(w if w > 0 else 1.0)

        # --- Baca matriks nilai ---
        matriks = []
        for i in range(n_alt):
            baris = []
            for j in range(n_krit):
                val = safe_float(request.form.get(f'matriks_{i}_{j}', '0'), default=0.0)
                baris.append(val)
            matriks.append(baris)

        # --- Validasi minimal 2 alternatif ---
        if n_alt < 2:
            raise ValueError("Minimal 2 alternatif diperlukan.")

        # --- Jalankan PROMETHEE I ---
        hasil = promethee_i(alternatif, matriks, jenis, bobot)
        hasil['nama_kriteria'] = nama_kriteria

        # Simpan hasil ke session agar bisa diakses di halaman lengkap
        session['hasil'] = hasil

        return render_template('hasil.html', hasil=hasil)

    except Exception as e:
        return render_template('index.html', error=str(e))


@app.route('/hasil_lengkap', methods=['GET'])
def hasil_lengkap():
    """Halaman hasil lengkap: seluruh detail perhitungan PROMETHEE I."""
    hasil = session.get('hasil')
    if hasil is None:
        return render_template('index.html', error="Sesi habis atau tidak ada data. Silakan hitung ulang.")
    return render_template('hasil_lengkap.html', hasil=hasil)


if __name__ == '__main__':
    app.run(debug=True)
