-- Real-time v2 tables (22/12): 10-second timeline, comment intents, alerts, alert feedback.
-- Single source: common.SCHEMA_UPDATES runs this file on first use, on new and old Postgres volumes alike.
-- The lock keeps two services starting together from racing on CREATE TABLE IF NOT EXISTS.
SELECT pg_advisory_xact_lock(20261222);

CREATE TABLE IF NOT EXISTS timeline_10s (
    stream_id      TEXT NOT NULL,
    t0             INTEGER NOT NULL CHECK (t0 >= 0 AND t0 % 10 = 0),
    viewers_avg    DOUBLE PRECISION,
    viewers_first  INTEGER,
    viewers_last   INTEGER,
    viewers_max    INTEGER,
    viewers_n      INTEGER NOT NULL DEFAULT 0,
    comments       INTEGER NOT NULL DEFAULT 0,
    commenters     INTEGER NOT NULL DEFAULT 0,
    c_hoi_gia      INTEGER NOT NULL DEFAULT 0,
    c_hoi_tt       INTEGER NOT NULL DEFAULT 0,
    c_chot         INTEGER NOT NULL DEFAULT 0,
    c_che          INTEGER NOT NULL DEFAULT 0,
    c_chao         INTEGER NOT NULL DEFAULT 0,
    c_spam         INTEGER NOT NULL DEFAULT 0,
    likes          INTEGER NOT NULL DEFAULT 0,
    gifts          INTEGER NOT NULL DEFAULT 0,
    n_ban          INTEGER NOT NULL DEFAULT 0,
    n_gia_chot     INTEGER NOT NULL DEFAULT 0,
    n_khac         INTEGER NOT NULL DEFAULT 0,
    pinned_id      TEXT,
    product        TEXT,
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (stream_id, t0)
);
CREATE INDEX IF NOT EXISTS idx_timeline_10s_updated ON timeline_10s (stream_id, updated_at);

CREATE TABLE IF NOT EXISTS comment_labels (
    stream_id   TEXT NOT NULL,
    seq         BIGINT NOT NULL,
    label       TEXT NOT NULL CHECK (label IN ('hoi_gia', 'hoi_tt', 'chot', 'che', 'chao', 'spam')),
    score       DOUBLE PRECISION,
    model       TEXT NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (stream_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_comment_labels_updated ON comment_labels (stream_id, updated_at);

CREATE TABLE IF NOT EXISTS alerts (
    stream_id   TEXT NOT NULL,
    alert_id    TEXT NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN ('tu_cam', 'cau_hoi', 'xem_tut', 'hinh_tinh', 'thieu_sang', 'nhip')),
    state       TEXT NOT NULL CHECK (state IN ('nghi_ngo', 'xac_nhan', 'huy', 'xong')),
    severity    INTEGER NOT NULL CHECK (severity BETWEEN 1 AND 3),
    t           DOUBLE PRECISION NOT NULL,
    t_end       DOUBLE PRECISION,
    title       TEXT NOT NULL,
    suggest     TEXT NOT NULL DEFAULT '',
    evidence    JSONB NOT NULL DEFAULT '{}'::jsonb,
    source      TEXT NOT NULL,
    ts_wall     DOUBLE PRECISION,
    emitted_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (stream_id, alert_id)
);
CREATE INDEX IF NOT EXISTS idx_alerts_updated ON alerts (stream_id, updated_at);

CREATE TABLE IF NOT EXISTS alert_feedback (
    stream_id   TEXT NOT NULL,
    alert_id    TEXT NOT NULL,
    verdict     TEXT NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (stream_id, alert_id)
);
-- 23/12: bi_phat = TikTok took points off for this sentence (the shop copies it from its violation page)
ALTER TABLE alert_feedback DROP CONSTRAINT IF EXISTS alert_feedback_verdict_check;
ALTER TABLE alert_feedback ADD CONSTRAINT alert_feedback_verdict_check CHECK (verdict IN ('dung', 'bao_nham', 'bi_phat'));
