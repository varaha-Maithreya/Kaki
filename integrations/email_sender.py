import os
import re
import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

_ADDRESS_RE = re.compile(r"[^@\s,;<>]+@[^@\s,;<>]+\.[^@\s,;<>]+")


def send_email(to_email: str, subject: str, body: str) -> str:
    """Send an email using SMTP."""
    # Reject CR/LF so untrusted text (from the LLM or a caller) can't inject extra headers/recipients.
    if any(c in field for field in (to_email, subject) for c in "\r\n"):
        return "Refused: newline characters are not allowed in the recipient or subject."
    if not _ADDRESS_RE.fullmatch(to_email):
        return "Refused: invalid recipient address."

    smtp_server = os.environ.get("SMTP_SERVER", "smtp.gmail.com")
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ.get("SMTP_USER")
    smtp_pass = os.environ.get("SMTP_PASS")

    if not smtp_user or not smtp_pass:
        # Mock sending if credentials are not provided
        print(f"[Mock Email] To: {to_email} | Subject: {subject}\nBody:\n{body}")
        return f"Mock email sent to {to_email}. Please set SMTP_USER and SMTP_PASS environment variables for actual sending."

    try:
        msg = MIMEMultipart()
        msg['From'] = smtp_user
        msg['To'] = to_email
        msg['Subject'] = subject

        msg.attach(MIMEText(body, 'plain'))

        with smtplib.SMTP(smtp_server, smtp_port, timeout=20) as server:
            server.starttls(context=ssl.create_default_context())
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)

        return f"Email successfully sent to {to_email}."
    except Exception as e:
        print(f"[email_sender] send failed: {e!r}")
        return "Failed to send email."


if __name__ == "__main__":
    # Test script usage
    import sys
    if len(sys.argv) >= 4:
        to_email = sys.argv[1]
        subject = sys.argv[2]
        body = sys.argv[3]
        result = send_email(to_email, subject, body)
        print(result)
    else:
        print("Usage: python email_sender.py <to_email> <subject> <body>")
