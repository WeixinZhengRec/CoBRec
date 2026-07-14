import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy import stats

# ============ 修复项1：替换为无头环境专用的Agg后端，解决兼容报错 (核心修复) ============
plt.switch_backend('Agg')  # 无头环境专属后端，无tk依赖，Windows/Mac/Linux/沙盒全兼容

# ===================== 1. 核心参数设置 (所有参数一键修改) =====================
mu = 0       # 高斯分布均值
sigma = 1    # 高斯分布标准差
sample_size = 100000  # 十万样本量，分布极致平滑无毛刺
coef = 0.7   # 幂次项的系数 0.7，可一键修改
betas = [1,2,3,4,5]   # 核心：一次性设置所有要对比的幂次 beta=1,2,3,4,5
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#d62728'] # 配套5种颜色

# ===================== 2. 核心步骤：高斯抽样 + CDF计算 + 基础分布计算 =====================
x1 = norm.rvs(loc=mu, scale=sigma, size=sample_size, random_state=42)
x2 = norm.rvs(loc=mu, scale=sigma, size=sample_size, random_state=123)
u1 = norm.cdf(x1, loc=mu, scale=sigma)
u2 = norm.cdf(x2, loc=mu, scale=sigma)
product_u1u2 = u1 * u2        # 两个CDF值的乘积分布 (取值0-1)
mean_u1u2 = (u1 + u2) / 2     # 两个CDF值的平均值分布 (取值0-1)

# ===================== 3. 绘图：五图横向并列 + 双Y轴 + 极致可视化 =====================
plt.figure(figsize=(28, 7), dpi=120)  # 优化画布尺寸：28是黄金适配值，避免渲染失败

# ===== 图1：单个CDF值 u1=F(x1) 的概率分布直方图 + 核密度曲线 =====
plt.subplot(1, 5, 1)
plt.hist(u1, bins=120, density=True, alpha=0.7, color='#808080', edgecolor='white', linewidth=0.4, label='u1=F(x1) 分布直方图')
kernel = stats.gaussian_kde(u1)
u_range = np.linspace(0, 1, 2000)
plt.plot(u_range, kernel(u_range), color='#808080', linewidth=2.5, label='核密度拟合曲线')
plt.title(f'1. 单个CDF值：u₁=F(x₁) 的分布\n(样本量={sample_size})', fontsize=12, pad=15)
plt.xlabel('u₁ = F(x₁) (CDF值)', fontsize=11)
plt.ylabel('概率密度', fontsize=11)
plt.xlim(0, 1)
plt.xticks(np.arange(0, 1.01, 0.1))
plt.legend(loc='upper center')
plt.grid(alpha=0.3)

# ===== 图2：两个独立CDF值乘积 p=u1×u2 的概率分布 =====
plt.subplot(1, 5, 2)
plt.hist(product_u1u2, bins=120, density=True, alpha=0.7, color='#808080', edgecolor='white', linewidth=0.4, label='p=u₁×u₂ 分布直方图')
kernel_product = stats.gaussian_kde(product_u1u2)
p_range = np.linspace(0, 1, 200)
plt.plot(p_range, kernel_product(p_range), color='#808080', linewidth=2.5, label='核密度拟合曲线')
plt.title(f'2. 两个CDF值的乘积：p=u₁×u₂ 的分布', fontsize=12, pad=15)
plt.xlabel('乘积', fontsize=11)
plt.ylabel('概率密度', fontsize=11)
plt.xlim(0, 1)
plt.xticks(np.arange(0, 1.01, 0.1))
plt.legend(loc='upper right')
plt.grid(alpha=0.3)

# ===== 图3：两个独立CDF值的平均值 m=(u1+u2)/2 的概率分布 =====
plt.subplot(1, 5, 3)
plt.hist(mean_u1u2, bins=120, density=True, alpha=0.7, color='#808080', edgecolor='white', linewidth=0.4, label='m=(u₁+u₂)/2 分布直方图')
kernel_mean = stats.gaussian_kde(mean_u1u2)
m_range = np.linspace(0, 1, 200)
plt.plot(m_range, kernel_mean(m_range), color='#808080', linewidth=2.5, label='核密度拟合曲线')
plt.title(f'3. 两个CDF值的平均值：m=(u₁+u₂)/2 分布', fontsize=12, pad=15)
plt.xlabel('均值', fontsize=11)
plt.ylabel('概率密度', fontsize=11)
plt.xlim(0, 1)
plt.xticks(np.arange(0, 1.01, 0.1))
plt.legend(loc='upper center')
plt.grid(alpha=0.3)

# ===== 图4 ✅ 双Y轴：左轴=概率密度，右轴=0.7×(乘积)^β 取值 =====
ax1 = plt.subplot(1, 5, 4)
ax1.hist(product_u1u2, bins=1200, density=True, alpha=0.2, color='#808080', edgecolor='white', linewidth=0.2)
for beta, color in zip(betas, colors):
    prod_beta_val = coef * (product_u1u2 ** beta)
    kernel_prod = stats.gaussian_kde(prod_beta_val)
    x_prod = np.linspace(0, 1, 2000)
    ax1.plot(x_prod, kernel_prod(coef * (x_prod ** beta)), color=color, linewidth=2.5, label=f'β={beta} : {coef}×(乘积)^{beta}')
ax1.set_title(f'4. 0.7×(乘积)^β 分布对比\nβ=1,2,3,4,5', fontsize=12, pad=15)
ax1.set_xlabel('乘积 (0~1)', fontsize=11)
ax1.set_ylabel('概率密度', fontsize=11, color='#808080')
ax1.tick_params(axis='y', labelcolor='#808080')
ax1.set_xlim(0, 1)
ax1.set_xticks(np.arange(0, 1.01, 0.1))
ax1.grid(alpha=0.3)
# 右轴配置
ax2 = ax1.twinx()
ax2.set_ylabel(f'{coef}×(乘积)^β 取值', fontsize=11, color='#d62728')
ax2.tick_params(axis='y', labelcolor='#d62728')
ax2.set_ylim(0, coef)
ax2.set_yticks(np.arange(0, coef+0.1, 0.1))
lines1, labels1 = ax1.get_legend_handles_labels()
ax1.legend(lines1, labels1, loc='upper right', fontsize=9)

# ===== 图5 ✅ 双Y轴：左轴=概率密度，右轴=0.7×(均值)^β 取值 =====
ax1 = plt.subplot(1, 5, 5)
ax1.hist(mean_u1u2, bins=1200, density=True, alpha=0.2, color='#808080', edgecolor='white', linewidth=0.2)
for beta, color in zip(betas, colors):
    mean_beta_val = coef * (mean_u1u2 ** beta)
    kernel_mean = stats.gaussian_kde(mean_beta_val)
    x_mean = np.linspace(0, 1, 2000)
    ax1.plot(x_mean, kernel_mean(coef * (x_mean ** beta)), color=color, linewidth=2.5, label=f'β={beta} : {coef}×(均值)^{beta}')
ax1.set_title(f'5. 0.7×(均值)^β 分布对比\nβ=1,2,3,4,5', fontsize=12, pad=15)
ax1.set_xlabel('均值 (0~1)', fontsize=11)
ax1.set_ylabel('概率密度', fontsize=11, color='#808080')
ax1.tick_params(axis='y', labelcolor='#808080')
ax1.set_xlim(0, 1)
ax1.set_xticks(np.arange(0, 1.01, 0.1))
ax1.grid(alpha=0.3)
# 右轴配置
ax2 = ax1.twinx()
ax2.set_ylabel(f'{coef}×(均值)^β 取值', fontsize=11, color='#d62728')
ax2.tick_params(axis='y', labelcolor='#d62728')
ax2.set_ylim(0, coef)
ax2.set_yticks(np.arange(0, coef+0.1, 0.1))
lines1, labels1 = ax1.get_legend_handles_labels()
ax1.legend(lines1, labels1, loc='upper right', fontsize=9)

# ============ 关键显示配置 ============
plt.tight_layout()  # 防重叠
plt.savefig('visualization_output.png', dpi=300)  # 高分辨率保存图像
# plt.show(block=True)  # 兼容所有环境的图像显示
# plt.close('all') # 运行结束后释放内存