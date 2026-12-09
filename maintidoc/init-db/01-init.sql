-- MAINTiDOC L2 - Initialisation PostgreSQL
-- Exécuté automatiquement au premier démarrage du container postgres

-- Utilisateurs et rôles
CREATE ROLE maintidoc_app WITH LOGIN PASSWORD 'maintidoc';

-- Schéma principal
CREATE SCHEMA IF NOT EXISTS maintidoc AUTHORIZATION maintidoc_app;

-- Table des documents (métadonnées + ACL)
CREATE TABLE IF NOT EXISTS maintidoc.documents (
    document_id VARCHAR(64) PRIMARY KEY,
    version VARCHAR(32) NOT NULL,
    format VARCHAR(32) NOT NULL,           -- pdf_numerique, pdf_scanne, etc.
    equipement_id VARCHAR(64) NOT NULL,
    famille VARCHAR(32) NOT NULL,          -- automobile, climatisation, etc.
    groupes_acces TEXT[] NOT NULL DEFAULT '{}',  -- ex: '{techniciens,ingenieurs}'
    fichier VARCHAR(256) NOT NULL,
    constructeur VARCHAR(64),
    modele VARCHAR(64),
    annee VARCHAR(16),
    langue VARCHAR(8) DEFAULT 'fr',
    pages_estimees INTEGER DEFAULT 0,
    notes TEXT,
    sha256 VARCHAR(64),
    date_ingestion TIMESTAMPTZ DEFAULT NOW(),
    date_maj TIMESTAMPTZ DEFAULT NOW()
);

-- Index pour recherches fréquentes
CREATE INDEX IF NOT EXISTS idx_documents_equipement ON maintidoc.documents(equipement_id);
CREATE INDEX IF NOT EXISTS idx_documents_famille ON maintidoc.documents(famille);
CREATE INDEX IF NOT EXISTS idx_documents_constructeur ON maintidoc.documents(constructeur);

-- Table des utilisateurs
CREATE TABLE IF NOT EXISTS maintidoc.utilisateurs (
    user_id VARCHAR(64) PRIMARY KEY,
    nom VARCHAR(128) NOT NULL,
    email VARCHAR(256) UNIQUE,
    groupes TEXT[] NOT NULL DEFAULT '{}',  -- ex: '{techniciens,admin}'
    actif BOOLEAN DEFAULT TRUE,
    date_creation TIMESTAMPTZ DEFAULT NOW(),
    date_derniere_connexion TIMESTAMPTZ
);

-- Table des groupes
CREATE TABLE IF NOT EXISTS maintidoc.groupes (
    groupe_id VARCHAR(64) PRIMARY KEY,
    description TEXT,
    documents_autorises TEXT[] NOT NULL DEFAULT '{}',  -- patterns: 'volkswagen-*', '*'
    date_creation TIMESTAMPTZ DEFAULT NOW()
);

-- Table d'audit des recherches (pour sécurité/traçabilité)
CREATE TABLE IF NOT EXISTS maintidoc.audit_recherches (
    id BIGSERIAL PRIMARY KEY,
    user_id VARCHAR(64) NOT NULL,
    query_text TEXT,
    has_image BOOLEAN DEFAULT FALSE,
    result_type VARCHAR(16),  -- texte, image, all
    nb_resultats INTEGER,
    duree_ms INTEGER,
    timestamp TIMESTAMPTZ DEFAULT NOW(),
    -- Pas de stockage des résultats pour confidentialité
    FOREIGN KEY (user_id) REFERENCES maintidoc.utilisateurs(user_id)
);

CREATE INDEX IF NOT EXISTS idx_audit_user_time ON maintidoc.audit_recherches(user_id, timestamp DESC);

-- Table pour tickets MCP (préparation L3/L4)
CREATE TABLE IF NOT EXISTS maintidoc.tickets (
    ticket_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id VARCHAR(64) NOT NULL,
    titre VARCHAR(256) NOT NULL,
    description TEXT,
    equipement_id VARCHAR(64),
    priorite VARCHAR(16) DEFAULT 'normale',  -- basse, normale, haute, critique
    statut VARCHAR(32) DEFAULT 'ouvert',     -- ouvert, en_cours, en_attente_validation, ferme
    assigne_a VARCHAR(64),
    date_creation TIMESTAMPTZ DEFAULT NOW(),
    date_maj TIMESTAMPTZ DEFAULT NOW(),
    date_fermeture TIMESTAMPTZ,
    FOREIGN KEY (user_id) REFERENCES maintidoc.utilisateurs(user_id)
);

CREATE INDEX IF NOT EXISTS idx_tickets_user ON maintidoc.tickets(user_id);
CREATE INDEX IF NOT EXISTS idx_tickets_statut ON maintidoc.tickets(statut);

-- Données initiales : groupes
INSERT INTO maintidoc.groupes (groupe_id, description, documents_autorises) VALUES
    ('admin', 'Accès complet à tous les documents', ARRAY['*']),
    ('techniciens', 'Accès aux manuels d''entretien et notices techniques', ARRAY['volkswagen-*', 'toyota-*', 'daikin-*']),
    ('ingenieurs', 'Accès aux manuels complets + documents techniques avancés', ARRAY['*']),
    ('clients', 'Accès limité aux manuels utilisateur', ARRAY['*-manuel-utilisateur', '*-guide-rapide'])
ON CONFLICT (groupe_id) DO NOTHING;

-- Données initiales : utilisateurs (mots de passe à gérer côté auth réel)
INSERT INTO maintidoc.utilisateurs (user_id, nom, email, groupes) VALUES
    ('ahmed', 'MASBAH Ahmed', 'ahmed.masbah@emsi.ma', ARRAY['techniciens', 'admin']),
    ('farah', 'HANTI Farah', 'farah.hanti@emsi.ma', ARRAY['ingenieurs', 'admin']),
    ('technicien1', 'Technicien Maintenance', 'tech1@garage.fr', ARRAY['techniciens']),
    ('ingenieur1', 'Ingénieur Études', 'ing1@bureau-etudes.fr', ARRAY['ingenieurs']),
    ('client1', 'Client Particulier', 'client@exemple.fr', ARRAY['clients'])
ON CONFLICT (user_id) DO NOTHING;

-- Données initiales : documents (depuis inventaire.csv)
INSERT INTO maintidoc.documents (document_id, version, format, equipement_id, famille, groupes_acces, fichier, constructeur, modele, annee, langue, pages_estimees, notes) VALUES
    ('volkswagen-troc-2024', '1.0', 'pdf_numerique', 'VW-TROC-2024', 'automobile', ARRAY['techniciens', 'ingenieurs', 'admin'], 'TROC.pdf', 'Volkswagen', 'T-Roc', '2024', 'fr', 320, 'Manuel complet T-Roc 2024'),
    ('renault-clio5-2024', '1.0', 'pdf_numerique', 'REN-CLIO5-2024', 'automobile', ARRAY['techniciens', 'ingenieurs', 'admin'], 'Clio_5_ph2_-_1457-3_FRA.pdf', 'Renault', 'Clio 5 Phase 2', '2024', 'fr', 280, 'Manuel Clio 5'),
    ('ds-ds7-2023', '1.0', 'pdf_numerique', 'DS-DS7-2023', 'automobile', ARRAY['techniciens', 'ingenieurs', 'admin'], 'DS7.pdf', 'DS Automobiles', 'DS 7', '2023', 'fr', 310, 'Manuel DS 7 Hybride'),
    ('generic-manuel-utilisateur', '1.0', 'pdf_numerique', 'GEN-MANUEL-UTIL', 'automobile', ARRAY['clients', 'techniciens', 'ingenieurs', 'admin'], 'Owners_Manual_fr.pdf', 'Générique', 'Manuel Utilisateur', '2023', 'fr', 150, 'Manuel utilisateur générique'),
    ('citroen-c4aircross-2022', '1.0', 'pdf_scanne', 'CIT-C4AIR-2022', 'automobile', ARRAY['techniciens', 'ingenieurs', 'admin'], 'C4-Aircross.pdf', 'Citroën', 'C4 Aircross', '2022', 'fr', 250, 'Manuel scanné - OCR variable'),
    ('cupra-leon-2023', '1.0', 'pdf_numerique', 'CUP-LEON-2023', 'automobile', ARRAY['techniciens', 'ingenieurs', 'admin'], 'CUPRA_LEON.pdf', 'CUPRA', 'León', '2023', 'fr', 290, 'Manuel CUPRA León'),
    ('volkswagen-golf8-2023', '1.0', 'pdf_numerique', 'VW-GOLF8-2023', 'automobile', ARRAY['techniciens', 'ingenieurs', 'admin'], 'golf-8.pdf', 'Volkswagen', 'Golf 8', '2023', 'fr', 300, 'Manuel Golf 8 MIB3'),
    ('toyota-corolla-2023', '1.0', 'pdf_numerique', 'TOY-COROLLA-2023', 'automobile', ARRAY['techniciens', 'ingenieurs', 'admin'], 'toyota_corolla.pdf', 'Toyota', 'Corolla', '2023', 'fr', 270, 'Manuel Corolla Hybrid')
ON CONFLICT (document_id) DO UPDATE SET
    version = EXCLUDED.version,
    format = EXCLUDED.format,
    equipement_id = EXCLUDED.equipement_id,
    famille = EXCLUDED.famille,
    groupes_acces = EXCLUDED.groupes_acces,
    fichier = EXCLUDED.fichier,
    constructeur = EXCLUDED.constructeur,
    modele = EXCLUDED.modele,
    annee = EXCLUDED.annee,
    langue = EXCLUDED.langue,
    pages_estimees = EXCLUDED.pages_estimees,
    notes = EXCLUDED.notes,
    date_maj = NOW();

-- Permissions
GRANT USAGE ON SCHEMA maintidoc TO maintidoc_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA maintidoc TO maintidoc_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA maintidoc TO maintidoc_app;

-- Fonction pour mise à jour automatique date_maj
CREATE OR REPLACE FUNCTION maintidoc.update_date_maj()
RETURNS TRIGGER AS $$
BEGIN
    NEW.date_maj = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Triggers sur tables principales
DROP TRIGGER IF EXISTS trigger_documents_maj ON maintidoc.documents;
CREATE TRIGGER trigger_documents_maj
    BEFORE UPDATE ON maintidoc.documents
    FOR EACH ROW EXECUTE FUNCTION maintidoc.update_date_maj();

DROP TRIGGER IF EXISTS trigger_tickets_maj ON maintidoc.tickets;
CREATE TRIGGER trigger_tickets_maj
    BEFORE UPDATE ON maintidoc.tickets
    FOR EACH ROW EXECUTE FUNCTION maintidoc.update_date_maj();