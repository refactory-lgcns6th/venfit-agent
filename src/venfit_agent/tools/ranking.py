"""Put the vendors that can be recommended in order, and say why a vendor was evaluated so."""

from datetime import timedelta, timezone

from .candidates import ACTIVE, Compared
from .rfq_mail import flat

KST = timezone(timedelta(hours=9))


def reason_for(found: Compared) -> str:
    total = len(found.match.results)
    counted = f"요청 규격 {total}개 중 {found.met}개가 맞음" if total else "확인할 규격 없음"
    as_of = found.vendor.biz_status_as_of
    checked = f"({as_of.astimezone(KST):%Y-%m-%d} 기준)" if as_of else ""
    erp = "ERP 거래 가능" if found.trading == "TRADABLE" else "ERP 미등록"
    return f"{flat(found.listing.raw_name)}: {counted}. {ACTIVE}{checked}, {erp}"


def rank_vendors(fit: dict[int, Compared]) -> list[int]:
    """The best first."""

    # shortcut: the ranking is provisional until the team settles it. Vendors whose spec names are
    # certain come first, then the order of T-07. Past trades do not count (SUP-02).
    def unsure(vendor_id: int) -> int:
        return sum(r.verdict == "MET" and not r.sure for r in fit[vendor_id].match.results)

    return sorted(fit, key=unsure)
