# Same patterns as the notebook's PII Removal cell; used only if the ML packages are not installed.
PII_PATTERNS = {
    "EMAIL_ADDR": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "URL_LINK":   r"(?:https?://|www\.)\S+",
    "PHONE_NUM":  r"(?<!\d)(?:(?:\+|00)20[\s-]?1[0125]|01[0125])(?:[\s-]?\d){8}(?!\d)",
    "ID_NUM":     r"(?<!\d)\d{14}(?!\d)",
    "IP_ADDR":    r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
}
