import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(db_path):
    conn = sqlite3.connect(db_path)

    query = """
    WITH purchase_agg AS (
        SELECT
            p.PONumber,
            COUNT(DISTINCT p.Brand) AS total_brands,
            SUM(p.Quantity) AS total_item_quantity,
            SUM(p.Dollars) AS total_item_dollars,
            AVG(julianday(p.ReceivingDate) - julianday(p.PODate)) AS avg_receiving_delay
        FROM purchases p
        GROUP BY p.PONumber
    )

    SELECT
        v.PONumber,
        v.Quantity AS invoice_quantity,
        v.Dollars AS invoice_dollars,
        v.Freight,
        (julianday(v.InvoiceDate) - julianday(v.PODate)) AS days_po_to_invoice,
        (julianday(v.PayDate) - julianday(v.InvoiceDate)) AS days_to_pay,
        pa.total_brands,
        pa.total_item_quantity,
        pa.total_item_dollars,
        pa.avg_receiving_delay
    FROM vendor_invoice v
    LEFT JOIN purchase_agg pa
        ON v.PONumber = pa.PONumber
    """

    df = pd.read_sql_query(query, conn)
    conn.close()

    return df


def create_target(df):
    def flag(row):
        if abs(row["invoice_dollars"] - row["total_item_dollars"]) > 5:
            return 1
        if row["avg_receiving_delay"] > 10:
            return 1
        return 0

    df["flag_invoice"] = df.apply(flag, axis=1)
    return df


def split_and_scale(df):
    features = [
        'invoice_quantity', 'invoice_dollars', 'Freight',
        'total_brands', 'total_item_quantity',
        'days_po_to_invoice', 'total_item_dollars','days_to_pay'
    ]

    X = df[features]
    y = df["flag_invoice"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler