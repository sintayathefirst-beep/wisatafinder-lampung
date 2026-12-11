import base64, json, os, re
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent          # semua path relatif: jalan di komputer mana saja
ASSETS = ROOT / "assets"
WARNA = {"Sedang": "#2f6fb5", "Rating tinggi": "#d0583a", "Sangat populer": "#2f9460"}
st.set_page_config(page_title="Wisata Lampung", page_icon="🗺️", layout="wide")

# ---------- FOTO ----------
def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")

def cari_foto(folder, nama):
    if folder.exists():
        for f in folder.iterdir():
            if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and slug(f.stem) == slug(nama):
                return f
    return None

def pasang_background():
    f = cari_foto(ASSETS, "background")
    if f:
        b64 = base64.b64encode(f.read_bytes()).decode()
        mime = {".jpg": "jpeg", ".jpeg": "jpeg"}.get(f.suffix.lower(), f.suffix[1:].lower())
        st.markdown(f"""<style>.stApp{{background:linear-gradient(rgba(255,255,255,.88),rgba(255,255,255,.88)),
        url(data:image/{mime};base64,{b64}) center/cover fixed}}</style>""", unsafe_allow_html=True)

# ---------- DATA ----------
@st.cache_data
def muat_data():
    d = pd.read_excel(ROOT / "data" / "data_rating.xlsx", header=2).iloc[:, 1:4]
    d.columns = ["wilayah", "tempat", "mentah"]
    x = d.mentah.astype(str).str.extract(r"^\s*([\d.,]+)\s*\(\s*([\d.,]+)\s*(rbu)?\s*\)")
    rating = pd.to_numeric(x[0].str.replace(",", "."), errors="coerce")
    d["rating"] = rating.where(rating <= 5, rating / 10)          # "41" -> 4.1
    ribu = x[2].notna()
    angka = x[1].str.replace(",", ".").where(ribu, x[1].str.replace(r"[.,]", "", regex=True))
    d["ulasan"] = pd.to_numeric(angka, errors="coerce") * ribu.map({True: 1000, False: 1})
    d["wilayah"] = d.wilayah.str.strip()
    return d.dropna(subset=["rating", "ulasan"]).drop(columns="mentah")

def agregasi(d):
    return d.groupby("wilayah", as_index=False).agg(
        objek=("tempat", "size"), ulasan=("ulasan", "sum"), rating=("rating", "mean"))

@st.cache_data
def klasterisasi(d):
    a = agregasi(d)
    X = StandardScaler().fit_transform(a[["ulasan", "rating"]])
    hasil = []
    for k in range(2, 7):
        m = KMeans(k, n_init=20, random_state=42).fit(X)
        hasil.append((k, m.inertia_, silhouette_score(X, m.labels_), davies_bouldin_score(X, m.labels_)))
    a["id"] = KMeans(3, n_init=20, random_state=42).fit_predict(X)
    rata = a.groupby("id")[["ulasan", "rating"]].mean()
    top = rata.ulasan.idxmax()
    tinggi = rata.drop(top).rating.idxmax()
    a["klaster"] = a.id.map(lambda i: "Sangat populer" if i == top else "Rating tinggi" if i == tinggi else "Sedang")
    return dict(zip(a.wilayah, a.klaster)), pd.DataFrame(hasil, columns=["K", "WCSS", "Silhouette", "Davies-Bouldin"])

@st.cache_data
def muat_geojson():
    """Ambil batas wilayah dari file HTML lama (blok id="d-geo")."""
    f = ROOT / "data" / "peta_wisata.html"
    if f.exists():
        m = re.search(r'id="d-geo">(.*?)</script>', f.read_text(encoding="utf-8"), re.S)
        if m:
            return json.loads(m.group(1))
    return None

pasang_background()
data = muat_data()
peta_klaster, evaluasi = klasterisasi(data)

# ---------- HEADER ----------
kiri, kanan = st.columns([1, 8], vertical_alignment="center")
logo = cari_foto(ASSETS, "logo")
if logo:
    kiri.image(str(logo))
kanan.title("Peta popularitas digital wisata Lampung")
kanan.caption("Pengelompokan K-Means 15 kabupaten/kota, Universitas Teknokrat Indonesia")

# ---------- FILTER ----------
with st.sidebar:
    st.header("Filter")
    f_wil = st.multiselect("Kabupaten/kota", sorted(data.wilayah.unique()), placeholder="Semua")
    f_kl = st.multiselect("Klaster", list(WARNA), placeholder="Semua")
    f_rt = st.slider("Rentang rating", 1.0, 5.0, (1.0, 5.0), 0.1)
    f_ul = st.number_input("Minimal ulasan per objek", 0, step=100)
    f_cari = st.text_input("Cari nama tempat")

mask = data.rating.between(f_rt[0] - 1e-9, f_rt[1] + 1e-9) & (data.ulasan >= f_ul)
if f_wil:
    mask &= data.wilayah.isin(f_wil)
if f_kl:
    mask &= data.wilayah.map(peta_klaster).isin(f_kl)
if f_cari:
    mask &= data.tempat.astype(str).str.contains(f_cari, case=False, regex=False)
df = data[mask]
agg = agregasi(df)
agg["klaster"] = agg.wilayah.map(peta_klaster)   # label klaster tetap dari data penuh

tab_peta, tab_grafik, tab_data, tab_foto, tab_ai = st.tabs(["Peta", "Grafik", "Data", "Destinasi", "Tanya Claude"])

if df.empty:
    for t in (tab_peta, tab_grafik, tab_data, tab_foto):
        t.info("Tidak ada data yang cocok. Longgarkan filter di samping.")
else:
    with tab_peta:
        c = st.columns(3)
        c[0].metric("Objek", f"{len(df):,}")
        c[1].metric("Total ulasan", f"{df.ulasan.sum():,.0f}")
        c[2].metric("Rata-rata rating", f"{df.rating.mean():.2f}")
        ukuran = st.radio("Warnai peta menurut", ["klaster", "ulasan", "rating"], horizontal=True)
        geo = muat_geojson()
        if geo:
            fig = px.choropleth_map(agg, geojson=geo, locations="wilayah", featureidkey="properties.name",
                color=ukuran, color_discrete_map=WARNA, color_continuous_scale="Blues",
                hover_data=["objek", "ulasan", "rating"], center={"lat": -4.9, "lon": 104.9},
                zoom=7, opacity=0.75, map_style="carto-positron", height=600)
            st.plotly_chart(fig)
        else:
            st.warning("Simpan kode HTML lama sebagai data/peta_wisata.html agar peta tematik muncul.")

    with tab_grafik:
        st.plotly_chart(px.scatter(agg, x="ulasan", y="rating", color="klaster", size="objek",
            text="wilayah", color_discrete_map=WARNA, title="Scatter plot klaster", height=500)
            .update_traces(textposition="top center"))
        st.plotly_chart(px.bar(agg.sort_values("ulasan"), x="ulasan", y="wilayah", color="klaster",
            orientation="h", color_discrete_map=WARNA, title="Distribusi ulasan per wilayah", height=500)
            .update_yaxes(categoryorder="total ascending"))
        st.plotly_chart(px.histogram(df, x="rating", nbins=30, title="Distribusi rating objek"))
        st.subheader("Evaluasi jumlah klaster")
        for col, nama in zip(st.columns(3), ["WCSS", "Silhouette", "Davies-Bouldin"]):
            col.plotly_chart(px.line(evaluasi, x="K", y=nama, markers=True, title=nama, height=300))

    with tab_data:
        st.dataframe(agg, hide_index=True)
        st.dataframe(df.sort_values("ulasan", ascending=False), hide_index=True)
        st.download_button("Unduh CSV", df.to_csv(index=False), "wisata_terfilter.csv")

    with tab_foto:
        teratas = df.sort_values("ulasan", ascending=False).groupby("wilayah").head(1)
        cols = st.columns(3)
        for i, r in enumerate(teratas.itertuples()):
            with cols[i % 3].container(border=True):
                foto = cari_foto(ASSETS / "wisata", r.tempat)
                if foto:
                    st.image(str(foto))
                else:
                    st.caption(f"Belum ada foto: assets/wisata/{slug(r.tempat)}.jpg")
                st.markdown(f"**{r.tempat}**")
                st.caption(f"{r.wilayah}, ★ {r.rating:.1f}, {r.ulasan:,.0f} ulasan")

# ---------- CHATBOT CLAUDE ----------
def rahasia(nama, default=""):
    try:
        return st.secrets[nama]
    except Exception:
        return os.getenv(nama, default)

with tab_ai:
    key = rahasia("ANTHROPIC_API_KEY") or st.text_input("API key Anthropic", type="password")
    riwayat = st.session_state.setdefault("chat", [])
    if st.button("Hapus percakapan"):
        riwayat.clear()
    kotak = st.container(height=420)
    for m in riwayat:
        kotak.chat_message(m["role"]).markdown(m["content"])
    tanya = st.chat_input("Tanya soal data wisata Lampung", disabled=not key)
    if tanya:
        import anthropic
        penuh = agregasi(data)
        penuh["klaster"] = penuh.wilayah.map(peta_klaster)
        top5 = data.sort_values("ulasan", ascending=False).groupby("wilayah").head(5)
        sistem = ("Jawab ringkas dalam bahasa Indonesia, hanya dari data berikut. "
                  "Jumlah ulasan adalah popularitas digital, bukan jumlah wisatawan.\n"
                  f"AGREGASI:\n{penuh.to_csv(index=False)}\nEVALUASI K:\n{evaluasi.to_csv(index=False)}\n"
                  f"TOP 5:\n{top5.to_csv(index=False)}\nSESUAI FILTER AKTIF:\n{agg.to_csv(index=False)}")
        kotak.chat_message("user").markdown(tanya)
        try:
            with kotak.chat_message("assistant"):
                with anthropic.Anthropic(api_key=key).messages.stream(
                        model=rahasia("CLAUDE_MODEL", "claude-sonnet-5-5"), max_tokens=2000,
                        system=sistem, messages=riwayat + [{"role": "user", "content": tanya}]) as s:
                    jawab = st.write_stream(s.text_stream)
            riwayat += [{"role": "user", "content": tanya}, {"role": "assistant", "content": jawab}]
        except anthropic.AuthenticationError:
            st.error("API key ditolak. Periksa lagi key-nya.")
        except anthropic.APIError as e:
            st.error(f"Claude gagal menjawab: {e}")
