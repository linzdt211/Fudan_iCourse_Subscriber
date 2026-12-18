"""Check WebVPN and CFFF with a fixed prompt, no course data or fallback."""

from src.ai import cfff
from src.api.webvpn import WebVPNSession
from src.runtime import config


def main() -> int:
    if not config.CFFF_API_KEY:
        print("::error::Missing CFFF_API_KEY")
        return 1
    if not (config.STUDENT_ID and config.PASSWORD and config.TOTP_SECRET):
        print("::error::Check STUID, UISPSW and UIS_TOTP_SECRET")
        return 1

    vpn = WebVPNSession()
    try:
        vpn.login()
        reply = cfff.complete(vpn, [
            {"role": "user", "content": "Reply with exactly CFFF_OK and nothing else."}
        ])
        if "CFFF_OK" not in reply:
            print("::error::CFFF returned an unexpected reply")
            return 1
    except cfff.CFFFError as exc:
        print(f"::error::{exc}")
        return 1
    except Exception as exc:
        # Authentication exceptions can carry ticket URLs or server responses.
        print(f"::error::WebVPN / CFFF check failed ({type(exc).__name__})")
        return 1
    finally:
        vpn.session.close()
    print(f"[OK] CFFF via WebVPN: {cfff.MODEL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
