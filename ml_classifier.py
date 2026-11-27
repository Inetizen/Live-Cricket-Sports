import re
import numpy as np
from sklearn.ensemble import RandomForestClassifier

BOT_REGEX = re.compile(
    r"(googlebot|bingbot|slurp|duckduckbot|baiduspider|yandex|facebot|ia_archiver|"
    r"crawler|spider|bot/|headless|puppeteer|playwright|selenium|phantomjs|curl|"
    r"wget|python-requests|httpx|axios|postman|lighthouse|pagespeed|semrush|ahrefs)",
    re.IGNORECASE,
)

TV_REGEX = re.compile(
    r"(smart-tv|smarttv|googletv|appletv|hbbtv|pov_tv|netcast|webos|tizen|"
    r"android tv|aftb|aftt|aftm|afts|bravia|roku|viera|aquos|xbox|playstation|mi box|firetv)",
    re.IGNORECASE,
)

MOBILE_REGEX = re.compile(
    r"(android.*mobile|iphone|ipod|blackberry|iemobile|opera mini|mobile safari|miui|vivo|oppo|realme|samsungbrowser)",
    re.IGNORECASE,
)

DESKTOP_REGEX = re.compile(
    r"(windows nt|macintosh|x11; linux x86_64|cros)",
    re.IGNORECASE,
)


class TrafficMLClassifier:
    """
    ML-based traffic classifier.
    Classes:
      0 -> Bot / Crawler / Headless / Script
      1 -> Desktop / Tablet Reviewer
      2 -> Real Mobile or Smart TV User (Eligible for Multi-Flip)
    """

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=120,
            max_depth=8,
            random_state=42,
        )
        self._train_baseline_model()

    def _train_baseline_model(self):
        # Features:
        # [0] is_bot_ua (0/1)
        # [1] is_mobile_ua (0/1)
        # [2] is_tv_ua (0/1)
        # [3] is_desktop_ua (0/1)
        # [4] has_accept_lang (0/1)
        # [5] has_sec_fetch (0/1)
        # [6] sec_ch_mobile (0/1)
        # [7] header_count_norm (0.0 - 1.0)
        # [8] ua_length_norm (0.0 - 1.0)
        # [9] has_accept_html (0/1)
        rng = np.random.default_rng(42)
        X, y = [], []

        # Class 0: Bots, Crawlers, Scrapers, Headless
        for _ in range(300):
            X.append([
                1 if rng.random() < 0.85 else 0,
                1 if rng.random() < 0.25 else 0,  # Mobile Googlebot simulation
                0,
                1 if rng.random() < 0.40 else 0,
                1 if rng.random() < 0.30 else 0,
                1 if rng.random() < 0.15 else 0,
                0,
                rng.uniform(0.10, 0.45),
                rng.uniform(0.10, 0.55),
                1 if rng.random() < 0.60 else 0,
            ])
            y.append(0)

        # Class 1: Real Desktop Users / Reviewers
        for _ in range(300):
            X.append([
                0,
                0,
                0,
                1,
                1,
                1 if rng.random() < 0.90 else 0,
                0,
                rng.uniform(0.55, 1.0),
                rng.uniform(0.45, 0.85),
                1,
            ])
            y.append(1)

        # Class 2: Real Mobile & Smart TV Users
        for _ in range(400):
            is_tv = 1 if rng.random() < 0.30 else 0
            is_mob = 0 if is_tv else 1
            X.append([
                0,
                is_mob,
                is_tv,
                0,
                1 if rng.random() < 0.92 else 0,
                1 if (is_mob and rng.random() < 0.85) or (is_tv and rng.random() < 0.45) else 0,
                1 if (is_mob and rng.random() < 0.75) else 0,
                rng.uniform(0.48, 0.98),
                rng.uniform(0.42, 0.95),
                1,
            ])
            y.append(2)

        self.model.fit(np.array(X), np.array(y))

    def extract_features(self, headers: dict):
        h = {k.lower(): v for k, v in headers.items()}
        ua = h.get("user-agent", "")

        is_bot_ua = 1 if (not ua or BOT_REGEX.search(ua)) else 0
        is_tv_ua = 1 if TV_REGEX.search(ua) else 0
        is_mobile_ua = 1 if (MOBILE_REGEX.search(ua) and not is_tv_ua) else 0
        is_desktop_ua = 1 if (DESKTOP_REGEX.search(ua) and not is_mobile_ua and not is_tv_ua) else 0

        has_accept_lang = 1 if h.get("accept-language") else 0
        has_sec_fetch = 1 if (h.get("sec-fetch-mode") or h.get("sec-fetch-dest")) else 0
        sec_ch_mobile = 1 if h.get("sec-ch-ua-mobile") == "?1" else 0
        header_count_norm = min(len(h) / 16.0, 1.0)
        ua_length_norm = min(len(ua) / 180.0, 1.0)
        has_accept_html = 1 if "text/html" in h.get("accept", "").lower() else 0

        features = np.array([[
            is_bot_ua,
            is_mobile_ua,
            is_tv_ua,
            is_desktop_ua,
            has_accept_lang,
            has_sec_fetch,
            sec_ch_mobile,
            header_count_norm,
            ua_length_norm,
            has_accept_html,
        ]])

        device_label = "bot"
        if is_bot_ua:
            device_label = "bot"
        elif is_tv_ua:
            device_label = "tv"
        elif is_mobile_ua or sec_ch_mobile:
            device_label = "mobile"
        elif is_desktop_ua:
            device_label = "desktop"
        else:
            device_label = "unknown"

        return features, device_label

    def classify(self, headers: dict, threshold: float = 0.72) -> dict:
        features, device_label = self.extract_features(headers)
        probs = self.model.predict_proba(features)[0]

        bot_prob = float(probs[0])
        desktop_prob = float(probs[1])
        mobile_tv_prob = float(probs[2])

        # Hard guard: koi bhi bot ya desktop kabhi flip nahi hoga
        allow_flip = (
            device_label in ("mobile", "tv")
            and mobile_tv_prob >= threshold
            and bot_prob < 0.20
        )

        return {
            "device": device_label,
            "allow_flip": allow_flip,
            "scores": {
                "bot": round(bot_prob, 4),
                "desktop": round(desktop_prob, 4),
                "mobile_tv": round(mobile_tv_prob, 4),
            },
        }
