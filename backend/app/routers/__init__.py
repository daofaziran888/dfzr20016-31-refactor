"""业务路由汇总：所有模块共用一套资源路由，由领域服务完成分派。"""
from __future__ import annotations

from app.routers import evidence, resource

# 评分取证路由含 /api/feature 固定路径，须排在通用 /api/{module} 之前。
ROUTERS = [evidence, resource]
