.bail on
.headers off
.mode list

-- 1. Basic CRUD + Aggregates
CREATE TABLE t1(id INTEGER PRIMARY KEY, name TEXT, val REAL, qty INT);
INSERT INTO t1 VALUES(1,'alpha',10.5,3),(2,'beta',20.25,5),(3,'gamma',30.75,2),(4,'delta',15.0,4),(5,'epsilon',25.5,6);
SELECT 'basic', COUNT(*), SUM(val), ROUND(AVG(val), 6), SUM(qty) FROM t1;

-- 2. FP & int64 edge cases
SELECT 'fp_check', printf('%.14g', 3.141592653589793 * 2.0), CAST(1e2 AS INT), printf('%.10g', 0.1 + 0.2);
SELECT 'int64', 9223372036854775807, -9223372036854775807 - 1;
SELECT 'fp_neg_zero', printf('%.1f', -0.0), printf('%.6f', 1.0 / 7.0), printf('%.12g', 123456.789012345);
SELECT 'div_mod', -17 / 5, -17 % 5, 17 / -5, 17 % -5, -17 / -5;

-- 3. 10,000-row recursive CTE insert + B-tree index + joins + subqueries
CREATE TABLE big(id INTEGER PRIMARY KEY, grp INT, score REAL, label TEXT);
WITH RECURSIVE cnt(x) AS (
    SELECT 1
    UNION ALL
    SELECT x + 1 FROM cnt WHERE x < 10000
)
INSERT INTO big(id, grp, score, label)
SELECT x, x % 17, (x * 1.375) - (x / 100) * 13.25, 'item_' || (x % 97)
FROM cnt;
CREATE INDEX idx_big_grp_score ON big(grp, score);

CREATE TABLE groups(grp INTEGER PRIMARY KEY, gname TEXT, weight REAL);
WITH RECURSIVE g(x) AS (SELECT 0 UNION ALL SELECT x + 1 FROM g WHERE x < 17)
INSERT INTO groups SELECT x, 'G' || x, (x + 1) * 0.5 FROM g;

SELECT 'big_agg', COUNT(*), printf('%.6f', SUM(score)), printf('%.6f', AVG(score)), MIN(score), MAX(score) FROM big;
SELECT 'join_top', g.gname, COUNT(*), printf('%.4f', SUM(b.score * g.weight))
FROM big b JOIN groups g ON b.grp = g.grp
GROUP BY g.grp
ORDER BY g.grp
LIMIT 5;

SELECT 'subq', COUNT(*) FROM big WHERE score > (SELECT AVG(score) FROM big) AND grp IN (2, 5, 11, 13);

-- 4. Window functions
SELECT 'win', id, grp, printf('%.2f', score),
       ROW_NUMBER() OVER (PARTITION BY grp ORDER BY score DESC) AS rn,
       printf('%.2f', SUM(score) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)) AS run_sum
FROM big
WHERE id <= 12
ORDER BY id;

-- 5. Views & Triggers
CREATE VIEW v_grp_stats AS
SELECT grp, COUNT(*) AS n, ROUND(AVG(score), 4) AS avg_s FROM big GROUP BY grp;
SELECT 'view', grp, n, printf('%.4f', avg_s) FROM v_grp_stats WHERE grp IN (0, 8, 16) ORDER BY grp;

CREATE TABLE audit_log(id INTEGER PRIMARY KEY AUTOINCREMENT, action TEXT, ref_id INT, old_v REAL, new_v REAL);
CREATE TRIGGER tr_t1_upd AFTER UPDATE ON t1 BEGIN
    INSERT INTO audit_log(action, ref_id, old_v, new_v) VALUES('upd', OLD.id, OLD.val, NEW.val);
END;
UPDATE t1 SET val = val * 1.5 WHERE id IN (2, 4);
SELECT 'trigger', action, ref_id, old_v, new_v FROM audit_log ORDER BY id;

-- 6. JSON functions
SELECT 'json',
       json_extract('{"a":1,"b":[10,20,30],"c":{"k":"hello"}}', '$.b[1]'),
       json_extract('{"a":1,"b":[10,20,30],"c":{"k":"hello"}}', '$.c.k'),
       json_array_length('[1,2,3,4,5]');

-- 7. String / COLLATE / GLOB / LIKE / Hex
SELECT 'str', UPPER('hello sqlite'), LOWER('METAL PORT'), SUBSTR('abcdefghij', 3, 4), LENGTH('漢字test');
SELECT 'pat', COUNT(*) FROM big WHERE label LIKE 'item_1%' AND label GLOB 'item_1[0-5]';

-- 8. Recursive Fibonacci CTE
WITH RECURSIVE fib(n, a, b) AS (
    SELECT 0, 0, 1
    UNION ALL
    SELECT n + 1, b, a + b FROM fib WHERE n < 25
)
SELECT 'fib', n, a FROM fib WHERE n IN (10, 20, 25);

-- 9. Transaction rollback + Integrity check
BEGIN;
DELETE FROM big WHERE grp = 0;
SELECT 'in_txn', COUNT(*) FROM big;
ROLLBACK;
SELECT 'after_rb', COUNT(*) FROM big;
PRAGMA integrity_check;
