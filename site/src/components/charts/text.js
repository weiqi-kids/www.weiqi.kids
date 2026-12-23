// 圖表文字的英文版；英文頁用 lang="en" 切換。
const EN = {
  隨機: 'Random play', 發現規則: 'Learns the rules', 發現定式: 'Finds joseki', '超越 Fan Hui': 'Passes Fan Hui', '超越 Lee Sedol': 'Passes Lee Sedol', '超越原版 AlphaGo': 'Passes original AlphaGo',
  業餘強豪: 'Strong amateur', 'Fan Hui (職業二段)': 'Fan Hui (2 dan pro)', 'Lee Sedol (世界冠軍)': 'Lee Sedol (world champion)', '原版 AlphaGo': 'Original AlphaGo',
  '訓練時間（小時）': 'Training time (hours)', '訓練輪數（Epochs）': 'Training epochs', 自我對弈局數: 'Self-play games', 'ELO 評分': 'Elo rating', 'AlphaGo Zero 訓練曲線': 'AlphaGo Zero training curve',
  監督學習棋力成長: 'Strength from supervised learning', 自我對弈棋力成長: 'Strength from self-play', 監督學習: 'Supervised learning', 自我對弈: 'Self-play', 里程碑: 'Milestones', 人類水平參考線: 'Human reference levels',
  '訪問次數 (N)': 'Visits (N)', '平均價值 (Q)': 'Mean value (Q)', '先驗機率 (P)': 'Prior (P)', 'PUCT 分數': 'PUCT score', 'MCTS 搜索樹': 'MCTS search tree', '藍色路徑：PUCT 選擇的最佳路徑': 'Blue path: best path chosen by PUCT',
  已選擇節點: 'Selected node', 訪問次數: 'Visits', 平均價值: 'Mean value', 先驗機率: 'Prior', 選中路徑: 'Selected path', 其他節點: 'Other nodes', '節點大小 ∝ 訪問次數': 'Node size ∝ visits',
  位置: 'Point', 機率: 'Probability', 均勻分布: 'Uniform', 開局星位: 'Opening star points', '第 37 手': 'Move 37', 已選擇: 'Selected', 低機率: 'Low', 中機率: 'Medium', 高機率: 'High',
};
export const chartText = (lang) => (s) => (lang === 'en' && EN[s]) || s;
