-- 在目标数据库执行一次即可：启用 pgvector 扩展。
-- 执行方式示例：psql -U postgres -d fund_agent -f scripts/setup_pgvector.sql
CREATE EXTENSION IF NOT EXISTS vector;
