"""Interface Streamlit pour tester la recherche MAINTiDOC L2."""

import streamlit as st
import requests
import base64
from pathlib import Path
from PIL import Image
import io
import os

# Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="MAINTiDOC L2 - Recherche Multimodale",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styles personnalisés
st.markdown("""
<style>
    .result-card {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
        background: #fafafa;
    }
    .result-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    .reference-badge {
        background: #1f77b4;
        color: white;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.85em;
        font-weight: bold;
    }
    .score-badge {
        background: #2ca02c;
        color: white;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.85em;
    }
    .metadata-line {
        font-size: 0.85em;
        color: #666;
        margin: 2px 0;
    }
    .extrait-box {
        background: white;
        border: 1px solid #ddd;
        border-radius: 4px;
        padding: 12px;
        margin-top: 8px;
        font-family: monospace;
        font-size: 0.85em;
        white-space: pre-wrap;
        max-height: 200px;
        overflow-y: auto;
    }
    .image-thumb {
        max-width: 200px;
        max-height: 200px;
        border: 1px solid #ddd;
        border-radius: 4px;
    }
    .stats-box {
        background: #f0f2f6;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 16px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_session():
    """Session requests persistante."""
    return requests.Session()


def check_api_health():
    """Vérifie si l'API est accessible."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        return resp.status_code == 200, resp.json() if resp.status_code == 200 else None
    except Exception as e:
        return False, str(e)


def search_api(query: str, user_id: str, result_type: str, limit: int, image_file=None):
    """Appelle l'API de recherche."""
    session = get_session()

    if image_file:
        # Upload multipart
        files = {"image": (image_file.name, image_file.getvalue(), image_file.type)}
        data = {
            "query": query,
            "user_id": user_id,
            "result_type": result_type,
            "limit": limit,
        }
        resp = session.post(f"{API_URL}/search/upload", data=data, files=files, timeout=30)
    else:
        # JSON avec image base64 optionnelle
        payload = {
            "query": query,
            "user_id": user_id,
            "result_type": result_type,
            "limit": limit,
        }
        resp = session.post(f"{API_URL}/search", json=payload, timeout=30)

    if resp.status_code == 200:
        return resp.json()
    else:
        raise Exception(f"API Error {resp.status_code}: {resp.text}")


def main():
    # Sidebar - Configuration
    with st.sidebar:
        st.title("🔧 MAINTiDOC L2")
        st.caption("Recherche multimodale documentation automobile")

        # Health check
        st.subheader("📡 Statut API")
        healthy, health_data = check_api_health()

        if healthy:
            st.success("✅ API connectée")
            with st.expander("Détails"):
                st.json(health_data)
        else:
            st.error(f"❌ API inaccessible: {health_data}")
            st.info(f"URL: {API_URL}")

        st.divider()

        # Paramètres recherche
        st.subheader("⚙️ Paramètres")

        user_id = st.selectbox(
            "👤 Utilisateur",
            options=["ahmed", "farah", "technicien1", "ingenieur1", "client1"],
            index=0,
            help="Identifiant pour contrôle d'accès (ACL)"
        )

        result_type = st.radio(
            "📋 Type de résultats",
            options=["all", "texte", "image"],
            format_func=lambda x: {"all": "📝 Texte + 🖼️ Images", "texte": "📝 Texte uniquement", "image": "🖼️ Images uniquement"}[x],
            index=0,
        )

        limit = st.slider("🔢 Nombre de résultats", 1, 20, 5)

        st.divider()

        # Info utilisateur
        user_info = {
            "ahmed": {"nom": "MASBAH Ahmed", "groupes": "techniciens, admin"},
            "farah": {"nom": "HANTI Farah", "groupes": "ingenieurs, admin"},
            "technicien1": {"nom": "Technicien Maintenance", "groupes": "techniciens"},
            "ingenieur1": {"nom": "Ingénieur Études", "groupes": "ingenieurs"},
            "client1": {"nom": "Client Particulier", "groupes": "clients"},
        }
        info = user_info.get(user_id, {})
        st.caption(f"👤 {info.get('nom', user_id)}")
        st.caption(f"🔑 Groupes: {info.get('groupes', 'N/A')}")

    # Zone principale
    st.title("🔍 Recherche Documentation Automobile")
    st.markdown("Posez une question ou téléversez une photo de voyant/tableau de bord.")

    # Onglets pour différents modes
    tab1, tab2 = st.tabs(["💬 Question textuelle", "📸 Photo + Question"])

    with tab1:
        query = st.text_area(
            "Votre question",
            placeholder="Ex: Que signifie le voyant orange en forme de moteur sur mon T-Roc ?",
            height=100,
        )

        col1, col2 = st.columns([1, 4])
        with col1:
            search_btn = st.button("🔍 Rechercher", type="primary", use_container_width=True)

        if search_btn and query.strip():
            with st.spinner("Recherche en cours..."):
                try:
                    result = search_api(query, user_id, result_type, limit)
                    display_results(result)
                except Exception as e:
                    st.error(f"Erreur: {e}")
        elif search_btn:
            st.warning("Veuillez saisir une question")

    with tab2:
        st.markdown("**Téléversez une photo** (voyant, tableau de bord, défaut visuel...)")

        uploaded = st.file_uploader(
            "Image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Photo d'un voyant, du tableau de bord, ou d'un défaut visuel"
        )

        query2 = st.text_area(
            "Question (optionnel)",
            placeholder="Ex: Que signifie ce voyant ? / Quel est ce défaut ?",
            height=80,
        )

        if uploaded:
            # Afficher l'image uploadée
            img = Image.open(uploaded)
            st.image(img, caption="Image à analyser", width=300)

            # Convertir en bytes pour l'API
            img_bytes = io.BytesIO()
            img.save(img_bytes, format=img.format or "JPEG")
            img_bytes.seek(0)

            col1, col2 = st.columns([1, 4])
            with col1:
                search_btn2 = st.button("🔍 Analyser", type="primary", use_container_width=True)

            if search_btn2:
                with st.spinner("Analyse de l'image..."):
                    try:
                        # Créer un objet file-like pour l'upload
                        class UploadedFile:
                            def __init__(self, data, name, type_):
                                self._data = data
                                self.name = name
                                self.type = type_
                            def getvalue(self):
                                return self._data

                        uf = UploadedFile(img_bytes.getvalue(), uploaded.name, uploaded.type or "image/jpeg")
                        result = search_api(query2, user_id, result_type, limit, uf)
                        display_results(result)
                    except Exception as e:
                        st.error(f"Erreur: {e}")


def display_results(result: dict):
    """Affiche les résultats de recherche."""

    # Stats
    stats = result.get("stats", {})
    st.markdown(f"""
    <div class="stats-box">
        <strong>📊 Statistiques</strong><br>
        ⏱️ {stats.get('duration_ms', 0):.1f}ms |
        🎯 {stats.get('results_returned', 0)} résultats |
        📝 {stats.get('text_candidates', 0)} candidats texte |
        🖼️ {stats.get('visual_candidates', 0)} candidats visuel
    </div>
    """, unsafe_allow_html=True)

    results = result.get("results", [])

    if not results:
        st.warning("❌ Aucun résultat trouvé pour cet utilisateur (vérifiez les droits d'accès)")
        return

    st.subheader(f"📋 Résultats ({len(results)})")

    for r in results:
        # Carte résultat
        type_icon = {"texte": "📝", "tableau": "📊", "image": "🖼️"}.get(r["type"], "📄")

        st.markdown(f"""
        <div class="result-card">
            <div class="result-header">
                <span><strong>{r['reference']}</strong> {type_icon} {r['type'].upper()}</span>
                <span class="score-badge">Score: {r['score']:.4f}</span>
            </div>
            <div class="metadata-line">📄 <strong>{r['pdf']}</strong> — Page {r['page']}</div>
            <div class="metadata-line">🏭 {r['constructeur']} {r['modele']} ({r['annee']})</div>
            <div class="metadata-line">🔧 {r['equipement_id']} | 📂 {r['famille']}</div>
            <div class="metadata-line">🔑 Groupes: {', '.join(r['groupes_acces']) if r['groupes_acces'] else 'Aucun'}</div>
        </div>
        """, unsafe_allow_html=True)

        # Contenu selon le type
        col1, col2 = st.columns([2, 1])

        with col1:
            if r["extrait"]:
                with st.expander("📖 Voir l'extrait", expanded=True):
                    st.markdown(f'<div class="extrait-box">{r["extrait"]}</div>', unsafe_allow_html=True)

        with col2:
            if r["type"] == "image" and r["image_path"]:
                # Essayer d'afficher l'image depuis le stockage local
                # Note: en production, passer par MinIO ou endpoint dédié
                st.caption(f"🖼️ Image: {r['image_path']}")
                # Placeholder pour l'affichage réel
                st.info("💡 Image disponible via endpoint `/documents/{id}/image/{image_id}`")

        st.divider()


if __name__ == "__main__":
    main()