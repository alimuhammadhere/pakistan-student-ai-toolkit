"""Student debt and study-cost planner.

An exact amortization engine plus a deterministic scenario search over
repayment strategies (extra monthly amount, lump sums). Everything is
computed locally from numbers the student enters; nothing is fetched and
no lender data is bundled.

This is an educational calculator, not personalised financial advice. It
models a fixed annual interest rate compounded monthly, payments at the
end of each month, and no fees, taxes, grace periods, income-driven
plans or forgiveness programmes. Real loans (especially US federal loans)
have rules this simple model does not capture, so always check the
official terms before signing anything.

Money is handled with ``Decimal`` and rounded to cents each month, the
way a lender statement rounds, so schedules match hand-checked fixtures
to the cent instead of drifting with binary floating point.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CENT = Decimal("0.01")
# 100 years of monthly payments. A loan that needs longer than this at the
# given payment is reported as never paying off, not looped forever.
MAX_MONTHS = 1200

DISCLAIMER = (
    "Educational estimate only, not financial advice. It assumes a fixed "
    "rate compounded monthly, end-of-month payments, and no fees, taxes, "
    "grace periods or forgiveness programmes. Check your official loan "
    "terms before deciding."
)


def _money(value: Decimal | float | int | str) -> Decimal:
    try:
        amount = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError(f"not a valid amount: {value!r}") from error
    if not amount.is_finite():
        raise ValueError(f"amount must be finite: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class MonthRow:
    month: int
    payment: Decimal
    interest: Decimal
    principal_paid: Decimal
    balance: Decimal


@dataclass(frozen=True)
class RepaymentPlan:
    principal: Decimal
    annual_rate_percent: Decimal
    monthly_payment: Decimal
    extra_monthly: Decimal
    pays_off: bool
    months: int | None
    total_paid: Decimal | None
    total_interest: Decimal | None
    final_payment: Decimal | None
    schedule: tuple[MonthRow, ...]
    explanation: str


@dataclass(frozen=True)
class StrategyResult:
    name: str
    extra_monthly: Decimal
    pays_off: bool
    months: int | None
    total_interest: Decimal | None
    interest_saved: Decimal | None
    months_saved: int | None


def required_monthly_payment(
    principal: Decimal | float | int | str,
    annual_rate_percent: Decimal | float | int | str,
    term_months: int,
) -> Decimal:
    """Exact level monthly payment that clears the loan in ``term_months``.

    Uses the standard annuity formula; at zero interest it is simply
    principal / term. Rounded up to the next cent so the term is met.
    """
    amount = _money(principal)
    rate = Decimal(str(annual_rate_percent))
    if amount <= 0:
        raise ValueError("principal must be positive")
    if rate < 0:
        raise ValueError("annual rate cannot be negative")
    if term_months <= 0:
        raise ValueError("term must be at least 1 month")
    if rate == 0:
        payment = amount / term_months
    else:
        monthly = rate / Decimal(1200)
        factor = (1 + monthly) ** term_months
        payment = amount * monthly * factor / (factor - 1)
    # Round up so paying this amount never leaves a residue past the term.
    cents = (payment * 100).to_integral_value(rounding="ROUND_CEILING")
    return (cents / 100).quantize(CENT)


def plan_repayment(
    principal: Decimal | float | int | str,
    annual_rate_percent: Decimal | float | int | str,
    monthly_payment: Decimal | float | int | str,
    extra_monthly: Decimal | float | int | str = 0,
    lump_sums: dict[int, Decimal | float | int | str] | None = None,
    include_schedule: bool = False,
) -> RepaymentPlan:
    """Simulate month-by-month repayment until the balance reaches zero.

    ``lump_sums`` maps a 1-based month number to an extra one-off payment
    made that month. If the regular payment does not cover the first
    month's interest the balance never falls; that is flagged explicitly
    (``pays_off=False``) instead of looping.
    """
    balance = _money(principal)
    rate = Decimal(str(annual_rate_percent))
    payment = _money(monthly_payment)
    extra = _money(extra_monthly)
    if balance <= 0:
        raise ValueError("principal must be positive")
    if rate < 0:
        raise ValueError("annual rate cannot be negative")
    if payment <= 0:
        raise ValueError("monthly payment must be positive")
    if extra < 0:
        raise ValueError("extra monthly amount cannot be negative")
    lumps: dict[int, Decimal] = {}
    for month, amount in (lump_sums or {}).items():
        if month < 1:
            raise ValueError("lump-sum month must be 1 or later")
        lump = _money(amount)
        if lump < 0:
            raise ValueError("lump sum cannot be negative")
        lumps[month] = lumps.get(month, Decimal("0.00")) + lump

    monthly_rate = rate / Decimal(1200)
    regular = payment + extra
    first_interest = (balance * monthly_rate).quantize(
        CENT, rounding=ROUND_HALF_UP)
    if regular <= first_interest and not lumps:
        return RepaymentPlan(
            principal=balance,
            annual_rate_percent=rate,
            monthly_payment=payment,
            extra_monthly=extra,
            pays_off=False,
            months=None,
            total_paid=None,
            total_interest=None,
            final_payment=None,
            schedule=(),
            explanation=(
                f"Your payment of {regular} does not cover the first "
                f"month's interest of {first_interest}, so the balance "
                "would never fall. Increase the payment above "
                f"{first_interest} to start clearing the principal."
            ),
        )

    rows: list[MonthRow] = []
    total_paid = Decimal("0.00")
    total_interest = Decimal("0.00")
    month = 0
    while balance > 0:
        month += 1
        if month > MAX_MONTHS:
            return RepaymentPlan(
                principal=_money(principal),
                annual_rate_percent=rate,
                monthly_payment=payment,
                extra_monthly=extra,
                pays_off=False,
                months=None,
                total_paid=None,
                total_interest=None,
                final_payment=None,
                schedule=tuple(rows) if include_schedule else (),
                explanation=(
                    f"At {regular} a month this loan still has a balance "
                    f"after {MAX_MONTHS} months (100 years), so it is "
                    "reported as not paying off. Increase the payment."
                ),
            )
        interest = (balance * monthly_rate).quantize(
            CENT, rounding=ROUND_HALF_UP)
        due = balance + interest
        paid = min(regular + lumps.get(month, Decimal("0.00")), due)
        principal_paid = paid - interest
        balance = due - paid
        total_paid += paid
        total_interest += interest
        if include_schedule:
            rows.append(MonthRow(
                month=month, payment=paid, interest=interest,
                principal_paid=principal_paid, balance=balance))
        final_payment = paid

    years, rem_months = divmod(month, 12)
    span = (f"{years} year" + ("s" if years != 1 else "") + f" {rem_months} months") if years else f"{month} months"
    return RepaymentPlan(
        principal=_money(principal),
        annual_rate_percent=rate,
        monthly_payment=payment,
        extra_monthly=extra,
        pays_off=True,
        months=month,
        total_paid=total_paid,
        total_interest=total_interest,
        final_payment=final_payment,
        schedule=tuple(rows),
        explanation=(
            f"Paying {regular} a month clears {_money(principal)} at "
            f"{rate}% a year in {month} payments ({span}). You repay "
            f"{total_paid} in total, of which {total_interest} is interest."
        ),
    )


def compare_strategies(
    principal: Decimal | float | int | str,
    annual_rate_percent: Decimal | float | int | str,
    monthly_payment: Decimal | float | int | str,
    extra_options: list[Decimal | float | int | str],
) -> list[StrategyResult]:
    """Rank extra-monthly-payment strategies against the base payment.

    Deterministic ranking: strategies that pay off come first, ordered by
    total interest (lowest first), then months, then extra amount.
    Savings are measured against paying only ``monthly_payment``.
    """
    base = plan_repayment(principal, annual_rate_percent, monthly_payment)
    results: list[StrategyResult] = []
    seen: set[Decimal] = set()
    for option in extra_options:
        extra = _money(option)
        if extra in seen:
            continue
        seen.add(extra)
        plan = plan_repayment(
            principal, annual_rate_percent, monthly_payment,
            extra_monthly=extra)
        name = "base payment" if extra == 0 else f"+{extra} a month"
        interest_saved = None
        months_saved = None
        if plan.pays_off and base.pays_off:
            interest_saved = base.total_interest - plan.total_interest
            months_saved = base.months - plan.months
        results.append(StrategyResult(
            name=name,
            extra_monthly=extra,
            pays_off=plan.pays_off,
            months=plan.months,
            total_interest=plan.total_interest,
            interest_saved=interest_saved,
            months_saved=months_saved,
        ))
    results.sort(key=lambda r: (
        not r.pays_off,
        r.total_interest if r.total_interest is not None else Decimal("Infinity"),
        r.months if r.months is not None else MAX_MONTHS + 1,
        r.extra_monthly,
    ))
    return results


def parse_lump_sums(text: str | None) -> dict[int, Decimal]:
    """Parse ``month:amount,month:amount`` (e.g. ``6:500,18:1000``)."""
    if not text:
        return {}
    lumps: dict[int, Decimal] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(
                f"lump sum {part!r} must look like month:amount, e.g. 6:500")
        month_text, amount_text = part.split(":", 1)
        try:
            month = int(month_text.strip())
        except ValueError as error:
            raise ValueError(f"lump-sum month is not a number: {part!r}") from error
        lumps[month] = lumps.get(month, Decimal("0.00")) + _money(amount_text.strip())
    return lumps
