"""Deterministic synthetic transaction graph generator + Kaggle CSV loaders.

Clearly labels generated data as synthetic so benchmark reports never conflate
synthetic evaluation with real-world Kaggle/production datasets.

Supports dropping real Kaggle files into ``data/raw/``:
  - IEEE-CIS Fraud Detection: ``train_transaction.csv`` + ``train_identity.csv``
  - PaySim: ``PS_20174392719_1491952834427_log.csv``
"""

from __future__ import annotations

import csv
import hashlib
import math
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TransactionRecord:
    txn_id: str
    ts_hour: int
    account_id: str
    merchant_id: str
    device_id: str
    amount: float
    channel: str          # web | mobile | pos
    merchant_tier: str    # micro | mid | enterprise
    account_age_days: int
    is_new_device: int
    is_fraud: int
    fraud_pattern: str    # none | collusion_ring | shared_device_mule | velocity_burst | card_testing
    case_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_synthetic_transactions(
    n_accounts: int = 320,
    n_merchants: int = 90,
    n_devices: int = 360,
    n_normal_txns: int = 5200,
    n_fraud_rings: int = 12,
    n_velocity_accounts: int = 14,
    n_mule_devices: int = 10,
    horizon_hours: int = 24 * 60,
    seed: int = 42,
) -> tuple[list[TransactionRecord], list[dict[str, Any]]]:
    """Generate a time-ordered heterogeneous merchant-account-device dataset.

    Fraud signals are deliberately concentrated in *relational graph structure*
    (shared devices, collusion rings between accounts & merchants, bursty mule
    chains) alongside realistic overlapping noise so GraphSAGE can meaningfully
    be compared against tabular-only baselines on a strict time-based split.

    Returns ``(transactions, case_documents)`` where ``case_documents`` represent
    analyst investigation memos used for the GraphRAG vs. Dense RAG benchmark.
    """
    rng = random.Random(seed)

    accounts = [f"acct_{i:04d}" for i in range(n_accounts)]
    merchants = [f"mcht_{i:03d}" for i in range(n_merchants)]
    devices = [f"dev_{i:04d}" for i in range(n_devices)]

    account_age = {a: rng.randint(15, 1400) for a in accounts}
    # Map each normal account to a home device and 1-2 occasional devices
    home_device = {a: devices[i % n_devices] for i, a in enumerate(accounts)}
    extra_devices = {a: [rng.choice(devices) for _ in range(rng.randint(0, 2))] for a in accounts}

    merchant_tier: dict[str, str] = {}
    merchant_base_amt: dict[str, float] = {}
    for idx, m in enumerate(merchants):
        if idx < int(0.45 * n_merchants):
            merchant_tier[m] = "micro"
            merchant_base_amt[m] = rng.uniform(12.0, 65.0)
        elif idx < int(0.82 * n_merchants):
            merchant_tier[m] = "mid"
            merchant_base_amt[m] = rng.uniform(50.0, 220.0)
        else:
            merchant_tier[m] = "enterprise"
            merchant_base_amt[m] = rng.uniform(180.0, 950.0)

    # Planted fraud clusters spanning both train and test horizons so graph
    # generalization and temporal splits can both be evaluated realistically.
    ring_accounts: list[list[str]] = []
    ring_merchants: list[str] = []
    ring_devices: list[str] = []
    used_accounts: set[str] = set()
    used_merchants: set[str] = set()
    used_devices: set[str] = set()

    for r in range(n_fraud_rings):
        pool_a = [a for a in accounts if a not in used_accounts]
        pool_m = [m for m in merchants if m not in used_merchants]
        pool_d = [d for d in devices if d not in used_devices]
        r_accts = rng.sample(pool_a, 4)
        r_mcht = rng.choice(pool_m)
        r_dev = rng.choice(pool_d)
        used_accounts.update(r_accts)
        used_merchants.add(r_mcht)
        used_devices.add(r_dev)
        ring_accounts.append(r_accts)
        ring_merchants.append(r_mcht)
        ring_devices.append(r_dev)

    velocity_pool = [a for a in accounts if a not in used_accounts]
    velocity_accts = rng.sample(velocity_pool, min(n_velocity_accounts, len(velocity_pool)))
    used_accounts.update(velocity_accts)

    mule_dev_pool = [d for d in devices if d not in used_devices]
    mule_devs = rng.sample(mule_dev_pool, min(n_mule_devices, len(mule_dev_pool)))
    used_devices.update(mule_devs)
    mule_acct_groups: list[list[str]] = []
    remaining_accts = [a for a in accounts if a not in used_accounts]
    for _ in mule_devs:
        grp = rng.sample(remaining_accts, 3)
        mule_acct_groups.append(grp)
        remaining_accts = [a for a in remaining_accts if a not in grp]

    records: list[TransactionRecord] = []
    case_docs: list[dict[str, Any]] = []
    txn_counter = 0

    def next_id() -> str:
        nonlocal txn_counter
        txn_counter += 1
        return f"txn_{txn_counter:06d}"

    # 1. Normal background traffic (includes realistic high-value enterprise
    #    transactions to make subgroup false-positive audits meaningful).
    channels = ("web", "mobile", "pos")
    for _ in range(n_normal_txns):
        acct = rng.choice(accounts)
        mcht = rng.choice(merchants)
        tier = merchant_tier[mcht]
        base = merchant_base_amt[mcht]
        # Log-normal amount jitter around merchant baseline
        amount = round(max(3.5, base * math.exp(rng.gauss(0.0, 0.52))), 2)
        # Occasional shared/new legitimate device creates realistic ambiguity
        if rng.random() < 0.08 and extra_devices[acct]:
            dev = rng.choice(extra_devices[acct])
            is_new = 1
        elif rng.random() < 0.025:
            dev = rng.choice(devices)
            is_new = 1
        else:
            dev = home_device[acct]
            is_new = 0
        ts = rng.randint(0, horizon_hours - 1)
        ch = rng.choice(channels)
        records.append(
            TransactionRecord(
                txn_id=next_id(),
                ts_hour=ts,
                account_id=acct,
                merchant_id=mcht,
                device_id=dev,
                amount=amount,
                channel=ch,
                merchant_tier=tier,
                account_age_days=account_age[acct],
                is_new_device=is_new,
                is_fraud=0,
                fraud_pattern="none",
            )
        )

    # 2. Collusion rings: 4 accounts share 1 device hitting 1 colluding merchant
    #    repeatedly across BOTH train and test time windows.
    for r_idx, (r_accts, r_mcht, r_dev) in enumerate(zip(ring_accounts, ring_merchants, ring_devices)):
        case_id = f"case_ring_{r_idx:02d}"
        ring_txn_ids: list[str] = []
        base = merchant_base_amt[r_mcht]
        # Split burst windows across early (train), mid (val), and late (test)
        for center in (rng.randint(120, 720), rng.randint(820, 1080), rng.randint(1140, horizon_hours - 30)):
            n_hits = rng.randint(4, 7)
            for _ in range(n_hits):
                acct = rng.choice(r_accts)
                amount = round(max(18.0, base * rng.uniform(1.15, 2.35)), 2)
                ts = max(0, min(horizon_hours - 1, center + rng.randint(-10, 10)))
                tid = next_id()
                ring_txn_ids.append(tid)
                records.append(
                    TransactionRecord(
                        txn_id=tid,
                        ts_hour=ts,
                        account_id=acct,
                        merchant_id=r_mcht,
                        device_id=r_dev,
                        amount=amount,
                        channel="web",
                        merchant_tier=merchant_tier[r_mcht],
                        account_age_days=min(account_age[acct], rng.randint(12, 160)),
                        is_new_device=1,
                        is_fraud=1,
                        fraud_pattern="collusion_ring",
                        case_id=case_id,
                    )
                )
        case_docs.append(
            {
                "case_id": case_id,
                "pattern": "collusion_ring",
                "title": f"Merchant collusion review — repeated shared-device settlements ({case_id})",
                "summary": (
                    f"Investigators observed coordinated settlement spikes routing through merchant "
                    f"{r_mcht} ({merchant_tier[r_mcht]} tier) from linked accounts {', '.join(r_accts)} "
                    f"sharing hardware fingerprint {r_dev}. Amounts repeatedly exceeded normal merchant baseline "
                    f"by 1.2x-2.4x within tight 20-hour windows."
                ),
                "entities": [r_mcht, r_dev, *r_accts],
                "policy_ref": "POLICY-COLLUSION-04: Freeze payouts pending beneficiary verification when >=3 accounts share a device at one merchant.",
                "sample_txn_ids": ring_txn_ids[:6],
            }
        )

    # 3. Shared-device mule groups: multiple accounts cycle funds through 1 device
    #    across different merchants (harder for tabular features without graph hops).
    for m_idx, (grp, m_dev) in enumerate(zip(mule_acct_groups, mule_devs)):
        case_id = f"case_mule_{m_idx:02d}"
        mule_txn_ids: list[str] = []
        target_merchants = rng.sample(merchants, 3)
        for center in (rng.randint(160, 760), rng.randint(840, 1100), rng.randint(1140, horizon_hours - 24)):
            for _ in range(rng.randint(3, 5)):
                acct = rng.choice(grp)
                mcht = rng.choice(target_merchants)
                amount = round(max(25.0, merchant_base_amt[mcht] * rng.uniform(1.05, 1.95)), 2)
                ts = max(0, min(horizon_hours - 1, center + rng.randint(-6, 6)))
                tid = next_id()
                mule_txn_ids.append(tid)
                records.append(
                    TransactionRecord(
                        txn_id=tid,
                        ts_hour=ts,
                        account_id=acct,
                        merchant_id=mcht,
                        device_id=m_dev,
                        amount=amount,
                        channel="mobile",
                        merchant_tier=merchant_tier[mcht],
                        account_age_days=min(account_age[acct], rng.randint(10, 120)),
                        is_new_device=1,
                        is_fraud=1,
                        fraud_pattern="shared_device_mule",
                        case_id=case_id,
                    )
                )
        case_docs.append(
            {
                "case_id": case_id,
                "pattern": "shared_device_mule",
                "title": f"Mule device fan-out alert ({case_id})",
                "summary": (
                    f"Device {m_dev} authenticated {len(grp)} unrelated accounts ({', '.join(grp)}) "
                    f"transacting across merchants {', '.join(target_merchants)} in short mobile bursts. "
                    f"Consistent with account-takeover or mule cash-out infrastructure."
                ),
                "entities": [m_dev, *grp, *target_merchants],
                "policy_ref": "POLICY-ATO-02: Challenge step-up MFA and quarantine shared device when >=3 distinct accounts transact within 12h.",
                "sample_txn_ids": mule_txn_ids[:6],
            }
        )

    # 4. Velocity burst & card-testing accounts
    for v_idx, acct in enumerate(velocity_accts):
        case_id = f"case_vel_{v_idx:02d}"
        vel_txn_ids: list[str] = []
        burst_center = rng.randint(250, horizon_hours - 40)
        dev = rng.choice(devices)
        mcht = rng.choice(merchants)
        pattern = "card_testing" if v_idx % 2 == 0 else "velocity_burst"
        n_hits = rng.randint(6, 9)
        for step in range(n_hits):
            if pattern == "card_testing":
                amount = round(rng.uniform(1.0, 4.99), 2) if step < n_hits - 2 else round(rng.uniform(220.0, 780.0), 2)
            else:
                amount = round(merchant_base_amt[mcht] * rng.uniform(1.4, 2.8), 2)
            ts = max(0, min(horizon_hours - 1, burst_center + rng.randint(0, 3)))
            tid = next_id()
            vel_txn_ids.append(tid)
            records.append(
                TransactionRecord(
                    txn_id=tid,
                    ts_hour=ts,
                    account_id=acct,
                    merchant_id=mcht,
                    device_id=dev,
                    amount=amount,
                    channel="web",
                    merchant_tier=merchant_tier[mcht],
                    account_age_days=account_age[acct],
                    is_new_device=1,
                    is_fraud=1,
                    fraud_pattern=pattern,
                    case_id=case_id,
                )
            )
        case_docs.append(
            {
                "case_id": case_id,
                "pattern": pattern,
                "title": f"High-velocity {pattern.replace('_', ' ')} spike ({case_id})",
                "summary": (
                    f"Account {acct} executed {n_hits} rapid transactions at {mcht} using device {dev} "
                    f"inside a 4-hour burst window, consistent with {pattern.replace('_', ' ')}."
                ),
                "entities": [acct, mcht, dev],
                "policy_ref": "POLICY-VEL-01: Hold rapid-fire authorization bursts (>=5 txns/4h on new device) for automated risk review.",
                "sample_txn_ids": vel_txn_ids[:6],
            }
        )

    # Sort strictly by timestamp, then txn_id for deterministic temporal splits
    records.sort(key=lambda r: (r.ts_hour, r.txn_id))
    return records, case_docs


def save_transactions_csv(records: list[TransactionRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    fieldnames = list(records[0].to_dict().keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(r.to_dict())


def load_transactions_csv(path: Path) -> list[TransactionRecord]:
    out: list[TransactionRecord] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            out.append(
                TransactionRecord(
                    txn_id=row["txn_id"],
                    ts_hour=int(row["ts_hour"]),
                    account_id=row["account_id"],
                    merchant_id=row["merchant_id"],
                    device_id=row["device_id"],
                    amount=float(row["amount"]),
                    channel=row["channel"],
                    merchant_tier=row["merchant_tier"],
                    account_age_days=int(row["account_age_days"]),
                    is_new_device=int(row["is_new_device"]),
                    is_fraud=int(row["is_fraud"]),
                    fraud_pattern=row["fraud_pattern"],
                    case_id=row.get("case_id") or None,
                )
            )
    return out


def _stable_id(prefix: str, raw: str, mod: int = 1000000) -> str:
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()
    return f"{prefix}_{int(digest[:8], 16) % mod:06d}"


def load_ieee_cis_subset(
    transaction_csv: Path,
    identity_csv: Path | None = None,
    max_rows: int = 25000,
) -> list[TransactionRecord]:
    """Load real Kaggle IEEE-CIS Fraud Detection CSVs into TransactionRecord format.

    Place downloaded Kaggle files in ``data/raw/train_transaction.csv`` (and
    optionally ``train_identity.csv``). Uses deterministic MD5 hashing for IDs.
    """
    identity_map: dict[str, str] = {}
    if identity_csv and identity_csv.exists():
        with identity_csv.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                tid = row.get("TransactionID", "")
                dev = row.get("DeviceInfo") or row.get("id_31") or row.get("DeviceType") or ""
                if dev:
                    identity_map[tid] = _stable_id("dev", dev)

    records: list[TransactionRecord] = []
    with transaction_csv.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            if max_rows > 0 and idx >= max_rows:
                break
            amt = float(row.get("TransactionAmt") or 0.0)
            tier = "micro" if amt < 50 else ("mid" if amt < 250 else "enterprise")
            ts_sec = float(row.get("TransactionDT") or 0.0)
            tid = str(row.get("TransactionID", idx))
            card1 = row.get("card1") or "0"
            card2 = row.get("card2") or "0"
            prod = row.get("ProductCD") or "W"
            addr = row.get("addr1") or "0"
            p_email = row.get("P_emaildomain") or "unknown"
            acct_key = f"{card1}_{card2}"
            mcht_key = f"{prod}_{addr}_{p_email}"
            dev_id = identity_map.get(tid, _stable_id("dev", f"{card1}_{addr}_{p_email}"))
            records.append(
                TransactionRecord(
                    txn_id=f"ieee_{tid}",
                    ts_hour=int(ts_sec // 3600),
                    account_id=_stable_id("acct", acct_key),
                    merchant_id=_stable_id("mcht", mcht_key),
                    device_id=dev_id,
                    amount=amt,
                    channel="web" if prod in ("W", "C", "R") else ("mobile" if prod == "H" else "pos"),
                    merchant_tier=tier,
                    account_age_days=int(max(0.0, float(row["D1"]))) if row.get("D1") else 180,
                    is_new_device=1 if (row.get("D1") in ("", "0", "0.0")) else 0,
                    is_fraud=int(float(row.get("isFraud") or 0)),
                    fraud_pattern="ieee_cis_labeled" if row.get("isFraud") == "1" else "none",
                )
            )
    records.sort(key=lambda r: (r.ts_hour, r.txn_id))
    return records
