-- Analytical SQL used by the dashboard.

-- summary
SELECT COUNT(*)                     AS houses,
               ROUND(AVG(SalePrice), 0)     AS avg_price,
               ROUND(MIN(SalePrice), 0)     AS min_price,
               ROUND(MAX(SalePrice), 0)     AS max_price,
               ROUND(AVG(GrLivArea), 0)     AS avg_living_area
        FROM train;

-- price_hist
SELECT SalePrice FROM train;

-- price_by_neighborhood
SELECT Neighborhood,
               COUNT(*)                 AS n,
               ROUND(AVG(SalePrice), 0) AS avg_price
        FROM train
        GROUP BY Neighborhood
        ORDER BY avg_price DESC;

-- price_by_quality
SELECT OverallQual              AS quality,
               COUNT(*)                 AS n,
               ROUND(AVG(SalePrice), 0) AS avg_price
        FROM train
        GROUP BY OverallQual
        ORDER BY OverallQual;

-- price_by_year
SELECT CAST(YrSold AS INTEGER)  AS year,
               COUNT(*)                 AS n,
               ROUND(AVG(SalePrice), 0) AS avg_price
        FROM train
        GROUP BY YrSold
        ORDER BY year;

-- scatter_living
SELECT GrLivArea AS living_area, SalePrice, OverallQual AS quality
        FROM train;
