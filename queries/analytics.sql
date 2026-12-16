-- Star-Schema Analytical Queries for warehouse.sqlite

-- 1. Top 10 Customers by Total Lifetime Spend
SELECT
    c.customer_id,
    c.primary_region,
    COUNT(f.order_id) AS order_count,
    ROUND(SUM(f.total_amount), 2) AS lifetime_spend
FROM fact_sales f
JOIN dim_customer c ON c.customer_id = f.customer_id
GROUP BY c.customer_id, c.primary_region
ORDER BY lifetime_spend DESC
LIMIT 10;

-- 2. Quarterly Revenue Breakdown by Product Category
SELECT
    d.year,
    d.quarter,
    p.category,
    COUNT(f.order_id) AS orders,
    ROUND(SUM(f.total_amount), 2) AS revenue
FROM fact_sales f
JOIN dim_date d ON d.date_key = f.date_key
JOIN dim_product p ON p.product_id = f.product_id
GROUP BY d.year, d.quarter, p.category
ORDER BY d.year, d.quarter, revenue DESC;

-- 3. Regional Average Order Value (AOV)
SELECT
    region,
    COUNT(order_id) AS orders,
    ROUND(AVG(total_amount), 2) AS avg_order_value,
    ROUND(SUM(total_amount), 2) AS total_revenue
FROM fact_sales
GROUP BY region
ORDER BY total_revenue DESC;
