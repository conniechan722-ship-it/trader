"""
AI量化交易系统 - 基于Ollama多AI决策
从MongoDB提取dYdX数据，使用多个AI进行分析和决策
"""

import requests
import pymongo
from pymongo import MongoClient
from datetime import datetime, timedelta, timezone
import time
import logging
import json
import numpy as np
from typing import List, Dict, Tuple
import threading
from collections import deque

# Configuration
MONGO_URI = "mongodb+srv://heima99934179_db_user:Pzy3vybW9xhqDoPP@cluster0.dc1jhjj.mongodb.net/"
DB_NAME = "dydx"
OLLAMA_BASE_URL = "http://localhost:11434"  # Ollama API地址

# Trading Configuration
INITIAL_CAPITAL = 10000  # 初始资金 (USDT)
MAX_POSITION_SIZE = 0.3  # 最大单一持仓比例

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('trading_system.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def utc_now():
    """Get current UTC time"""
    return datetime.now(timezone.utc)


class OllamaClient:
    """Ollama API客户端"""
   
    def __init__(self, base_url=OLLAMA_BASE_URL):
        self.base_url = base_url
   
    def list_models(self):
        """获取可用模型列表"""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                data = response.json()
                models = [model['name'] for model in data.get('models', [])]
                return models
            return []
        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return []
   
    def generate(self, model, prompt, system_prompt=None):
        """调用Ollama生成响应"""
        try:
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False
            }
            if system_prompt:
                payload["system"] = system_prompt
           
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=60
            )
           
            if response.status_code == 200:
                data = response.json()
                return data.get('response', '')
            return None
        except Exception as e:
            logger.error(f"Error calling Ollama API: {e}")
            return None


class AIAgent:
    """单个AI代理"""
   
    def __init__(self, agent_id, model_name, initial_weight=1.0):
        self.agent_id = agent_id
        self.model_name = model_name
        self.weight = initial_weight
        self.performance_history = deque(maxlen=100)  # 保存最近100次预测结果
        self.total_predictions = 0
        self.correct_predictions = 0
   
    def update_performance(self, prediction, actual_result):
        """更新AI性能并调整权重"""
        # 计算预测得分 (0-1之间)
        score = self._calculate_score(prediction, actual_result)
        self.performance_history.append(score)
       
        self.total_predictions += 1
        if score > 0.5:
            self.correct_predictions += 1
       
        # 根据最近表现调整权重
        if len(self.performance_history) >= 10:
            recent_avg = np.mean(list(self.performance_history)[-10:])
            self.weight = max(0.1, min(2.0, recent_avg * 2))  # 权重范围 0.1-2.0
   
    def _calculate_score(self, prediction, actual_result):
        """计算预测得分"""
        # 根据预测类型计算得分
        if isinstance(prediction, dict):
            if 'direction' in prediction and 'direction' in actual_result:
                # 方向预测
                direction_correct = prediction['direction'] == actual_result['direction']
               
                # 幅度预测准确度
                if 'magnitude' in prediction and 'magnitude' in actual_result:
                    pred_mag = prediction['magnitude']
                    actual_mag = actual_result['magnitude']
                    magnitude_error = abs(pred_mag - actual_mag) / max(abs(actual_mag), 0.01)
                    magnitude_score = max(0, 1 - magnitude_error)
                else:
                    magnitude_score = 0.5
               
                # 综合得分
                return 0.7 * (1.0 if direction_correct else 0.0) + 0.3 * magnitude_score
       
        return 0.5  # 默认中等得分
   
    def get_accuracy(self):
        """获取准确率"""
        if self.total_predictions == 0:
            return 0.5
        return self.correct_predictions / self.total_predictions


class AITeam:
    """AI团队"""
   
    def __init__(self, team_name, num_agents, ollama_client, model_list=None):
        self.team_name = team_name
        self.ollama_client = ollama_client
        self.agents = []
       
        # 如果没有指定模型列表，获取可用模型
        if model_list is None:
            model_list = ollama_client.list_models()
            if not model_list:
                logger.warning("No models available, using default model")
                model_list = ["llama2"]
       
        # 创建AI代理
        for i in range(num_agents):
            model = model_list[i % len(model_list)]
            agent = AIAgent(f"{team_name}_{i}", model)
            self.agents.append(agent)
       
        logger.info(f"Created {team_name} with {num_agents} agents")
   
    def get_weighted_decision(self, prompt, system_prompt=None):
        """获取团队的加权决策"""
        decisions = []
       
        for agent in self.agents:
            response = self.ollama_client.generate(
                agent.model_name,
                prompt,
                system_prompt
            )
           
            if response:
                try:
                    # 尝试解析JSON响应
                    decision = json.loads(response)
                    decisions.append({
                        'agent_id': agent.agent_id,
                        'decision': decision,
                        'weight': agent.weight
                    })
                except json.JSONDecodeError:
                    # 如果不是JSON，尝试提取关键信息
                    decision = self._parse_text_response(response)
                    decisions.append({
                        'agent_id': agent.agent_id,
                        'decision': decision,
                        'weight': agent.weight
                    })
       
        # 加权聚合决策
        aggregated = self._aggregate_decisions(decisions)
        return aggregated
   
    def _parse_text_response(self, text):
        """解析文本响应"""
        text_lower = text.lower()
       
        decision = {
            'confidence': 0.5,
            'direction': 'HOLD'
        }
       
        # 检测方向
        if 'buy' in text_lower or 'long' in text_lower or 'bullish' in text_lower:
            decision['direction'] = 'BUY'
        elif 'sell' in text_lower or 'short' in text_lower or 'bearish' in text_lower:
            decision['direction'] = 'SELL'
       
        # 尝试提取数字作为置信度或幅度
        import re
        numbers = re.findall(r'\d+\.?\d*', text)
        if numbers:
            num = float(numbers[0])
            if 0 <= num <= 1:
                decision['confidence'] = num
            elif 0 <= num <= 100:
                decision['confidence'] = num / 100
       
        return decision
   
    def _aggregate_decisions(self, decisions):
        """聚合多个决策"""
        if not decisions:
            return {'direction': 'HOLD', 'confidence': 0.5, 'magnitude': 0}
       
        total_weight = sum(d['weight'] for d in decisions)
       
        # 聚合方向和置信度
        direction_votes = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
        weighted_confidence = 0
        weighted_magnitude = 0
       
        for d in decisions:
            weight = d['weight'] / total_weight
            decision = d['decision']
           
            direction = decision.get('direction', 'HOLD')
            direction_votes[direction] += weight
           
            confidence = decision.get('confidence', 0.5)
            weighted_confidence += confidence * weight
           
            magnitude = decision.get('magnitude', 0)
            weighted_magnitude += magnitude * weight
       
        # 最终决策
        final_direction = max(direction_votes.items(), key=lambda x: x[1])[0]
       
        return {
            'direction': final_direction,
            'confidence': weighted_confidence,
            'magnitude': weighted_magnitude,
            'votes': direction_votes
        }
   
    def update_team_performance(self, predictions, actual_results):
        """更新团队所有AI的性能"""
        for agent, pred in zip(self.agents, predictions):
            agent.update_performance(pred, actual_results)


class KellyCalculator:
    """凯利公式计算器"""
   
    @staticmethod
    def calculate_kelly_fraction(win_prob, win_rate, loss_rate):
        """
        计算凯利比例
        win_prob: 获胜概率 (0-1)
        win_rate: 获胜时的收益率
        loss_rate: 失败时的损失率 (正数)
        """
        if win_rate <= 0 or loss_rate <= 0 or win_prob <= 0 or win_prob >= 1:
            return 0
       
        # 凯利公式: f = (p * b - q) / b
        # p = 获胜概率, q = 失败概率, b = 赔率
        q = 1 - win_prob
        b = win_rate / loss_rate
       
        kelly = (win_prob * b - q) / b
       
        # 限制凯利比例在合理范围内
        kelly = max(0, min(kelly, 0.25))  # 最大25%
       
        return kelly


class TradingSystem:
    """交易系统主类"""
   
    def __init__(self, mongo_uri=MONGO_URI, db_name=DB_NAME):
        self.client = MongoClient(mongo_uri)
        self.db = self.client[db_name]
        self.ollama = OllamaClient()
       
        # 初始化各个团队
        model_list = self.ollama.list_models()
        logger.info(f"Available models: {model_list}")
       
        self.analysis_team = AITeam("Analysis", 10, self.ollama, model_list)
        self.probability_team = AITeam("Probability", 10, self.ollama, model_list)
        self.magnitude_team = AITeam("Magnitude", 10, self.ollama, model_list)
        self.position_team = AITeam("Position", 1, self.ollama, model_list)
       
        # 交易状态
        self.portfolio = {
            'cash': INITIAL_CAPITAL,
            'positions': {},  # {ticker: {'size': float, 'entry_price': float}}
            'total_value': INITIAL_CAPITAL,
            'trades_history': []
        }
       
        # 性能追踪
        self.performance_db = self.db['trading_performance']
        self.performance_db.create_index([('timestamp', -1)])
   
    def extract_market_data(self, ticker, lookback_hours=24):
        """从MongoDB提取市场数据"""
        cutoff = utc_now() - timedelta(hours=lookback_hours)
       
        # 提取价格数据
        prices = list(self.db['prices'].find(
            {'ticker': ticker, 'stored_at': {'$gte': cutoff}}
        ).sort('stored_at', -1).limit(1000))
       
        # 提取订单簿数据
        orderbooks = list(self.db['orderbooks'].find(
            {'ticker': ticker, 'timestamp': {'$gte': cutoff}}
        ).sort('timestamp', -1).limit(100))
       
        # 提取交易数据
        trades = list(self.db['trades'].find(
            {'ticker': ticker, 'stored_at': {'$gte': cutoff}}
        ).sort('stored_at', -1).limit(1000))
       
        # 提取VPIN数据
        vpin_data = list(self.db['vpin'].find(
            {'ticker': ticker, 'timestamp': {'$gte': cutoff}}
        ).sort('timestamp', -1).limit(100))
       
        return {
            'prices': prices,
            'orderbooks': orderbooks,
            'trades': trades,
            'vpin': vpin_data,
            'ticker': ticker
        }
   
    def prepare_analysis_prompt(self, market_data):
        """准备分析提示词"""
        ticker = market_data['ticker']
        prices = market_data['prices']
        orderbooks = market_data['orderbooks']
        vpin = market_data['vpin']
       
        # 计算统计指标
        if prices:
            latest_price = prices[0].get('close', 0)
            price_changes = [p.get('close', 0) for p in prices[:10]]
            volatility = np.std(price_changes) if len(price_changes) > 1 else 0
        else:
            latest_price = 0
            volatility = 0
       
        # VPIN指标
        latest_vpin = vpin[0].get('vpin', 0) if vpin else 0
       
        # 订单簿失衡
        orderbook_imbalance = 0
        if orderbooks:
            latest_ob = orderbooks[0]
            metrics = latest_ob.get('metrics', {})
            orderbook_imbalance = metrics.get('imbalance', 0)
       
        prompt = f"""
分析以下市场数据并给出交易建议:

资产: {ticker}
当前价格: {latest_price}
波动率: {volatility:.4f}
VPIN指标: {latest_vpin:.4f}
订单簿失衡: {orderbook_imbalance:.4f}

价格历史 (最近10个点):
{json.dumps([p.get('close') for p in prices[:10]], indent=2)}

请以JSON格式回复:
{{
    "direction": "BUY/SELL/HOLD",
    "confidence": 0.0-1.0,
    "reasoning": "分析理由"
}}
"""
        return prompt
   
    def prepare_probability_prompt(self, market_data, direction):
        """准备概率分析提示词"""
        prompt = self.prepare_analysis_prompt(market_data)
        prompt += f"\n\n请估计价格{direction}的概率(0-1之间的小数)，以JSON格式回复："
        prompt += '\n{"probability": 0.0-1.0, "reasoning": "理由"}'
        return prompt
   
    def prepare_magnitude_prompt(self, market_data, direction):
        """准备幅度预测提示词"""
        current_price = market_data['prices'][0].get('close', 0) if market_data['prices'] else 0
        prompt = self.prepare_analysis_prompt(market_data)
        prompt += f"\n\n当前价格: {current_price}"
        prompt += f"\n预测价格{direction}的幅度(百分比)，以JSON格式回复："
        prompt += '\n{"magnitude_percent": 预测的涨跌幅百分比, "reasoning": "理由"}'
        return prompt
   
    def analyze_position(self, ticker):
        """完整的持仓分析流程"""
        logger.info(f"Analyzing {ticker}...")
       
        # 1. 提取市场数据
        market_data = self.extract_market_data(ticker)
       
        if not market_data['prices']:
            logger.warning(f"No price data for {ticker}")
            return None
       
        # 2. 分析团队决策
        analysis_prompt = self.prepare_analysis_prompt(market_data)
        analysis_decision = self.analysis_team.get_weighted_decision(
            analysis_prompt,
            "你是一个专业的加密货币交易分析师。分析市场数据并给出交易建议。"
        )
       
        direction = analysis_decision['direction']
        logger.info(f"Analysis team decision: {direction} (confidence: {analysis_decision['confidence']:.2f})")
       
        if direction == 'HOLD':
            return {
                'action': 'HOLD',
                'ticker': ticker,
                'reasoning': 'Analysis team suggests holding'
            }
       
        # 3. 概率团队分析
        prob_prompt = self.prepare_probability_prompt(market_data, direction)
        prob_decision = self.probability_team.get_weighted_decision(
            prob_prompt,
            "你是概率分析专家，评估市场走势的概率。"
        )
       
        win_probability = prob_decision.get('confidence', 0.5)
        logger.info(f"Probability team estimate: {win_probability:.2%}")
       
        # 4. 赔率团队分析(预测涨跌幅度)
        mag_prompt = self.prepare_magnitude_prompt(market_data, direction)
        mag_decision = self.magnitude_team.get_weighted_decision(
            mag_prompt,
            "你是价格幅度预测专家，预测价格变动的幅度。"
        )
       
        expected_magnitude = abs(mag_decision.get('magnitude', 2.0))
        logger.info(f"Magnitude team estimate: {expected_magnitude:.2f}%")
       
        # 5. 凯利公式计算仓位
        win_rate = expected_magnitude / 100  # 转换为比例
        loss_rate = expected_magnitude / 100  # 假设盈亏对称
       
        kelly_fraction = KellyCalculator.calculate_kelly_fraction(
            win_probability,
            win_rate,
            loss_rate
        )
       
        # 6. 仓位控制团队决策
        position_prompt = f"""
市场分析结果:
- 建议方向: {direction}
- 获胜概率: {win_probability:.2%}
- 预期幅度: {expected_magnitude:.2f}%
- 凯利比例: {kelly_fraction:.2%}
- 当前资金: {self.portfolio['cash']:.2f} USDT
- 当前持仓: {json.dumps(self.portfolio['positions'], indent=2)}

请决定最终仓位大小(占总资金的比例，0-1之间)，以JSON格式回复:
{{"position_size": 0.0-1.0, "reasoning": "理由"}}
"""
       
        position_decision = self.position_team.get_weighted_decision(
            position_prompt,
            "你是仓位管理专家，基于凯利公式和风险管理决定最优仓位。"
        )
       
        position_size = min(
            position_decision.get('confidence', kelly_fraction),
            MAX_POSITION_SIZE,
            kelly_fraction * 0.5  # 使用半凯利
        )
       
        logger.info(f"Position team decision: {position_size:.2%} of capital")
       
        return {
            'action': direction,
            'ticker': ticker,
            'position_size': position_size,
            'win_probability': win_probability,
            'expected_magnitude': expected_magnitude,
            'kelly_fraction': kelly_fraction,
            'current_price': market_data['prices'][0].get('close', 0),
            'analysis': analysis_decision,
            'probability': prob_decision,
            'magnitude': mag_decision
        }
   
    def execute_decision(self, decision):
        """执行交易决策 (模拟)"""
        if decision is None or decision['action'] == 'HOLD':
            logger.info("No action taken")
            return
       
        ticker = decision['ticker']
        action = decision['action']
        position_size = decision['position_size']
        current_price = decision['current_price']
       
        # 计算交易金额
        total_capital = self.portfolio['cash'] + sum(
            pos['size'] * current_price
            for pos in self.portfolio['positions'].values()
        )
       
        trade_amount = total_capital * position_size
       
        if action == 'BUY':
            # 买入
            if self.portfolio['cash'] >= trade_amount:
                size = trade_amount / current_price
               
                if ticker in self.portfolio['positions']:
                    # 加仓
                    old_pos = self.portfolio['positions'][ticker]
                    new_size = old_pos['size'] + size
                    new_avg_price = (
                        old_pos['size'] * old_pos['entry_price'] +
                        size * current_price
                    ) / new_size
                   
                    self.portfolio['positions'][ticker] = {
                        'size': new_size,
                        'entry_price': new_avg_price
                    }
                else:
                    # 新建仓位
                    self.portfolio['positions'][ticker] = {
                        'size': size,
                        'entry_price': current_price
                    }
               
                self.portfolio['cash'] -= trade_amount
               
                logger.info(f"BUY {size:.4f} {ticker} at {current_price:.2f}")
               
                self.portfolio['trades_history'].append({
                    'timestamp': utc_now(),
                    'ticker': ticker,
                    'action': 'BUY',
                    'size': size,
                    'price': current_price,
                    'amount': trade_amount
                })
       
        elif action == 'SELL':
            # 卖出
            if ticker in self.portfolio['positions']:
                position = self.portfolio['positions'][ticker]
                sell_size = position['size'] * position_size
                sell_amount = sell_size * current_price
               
                position['size'] -= sell_size
                self.portfolio['cash'] += sell_amount
               
                if position['size'] < 0.0001:
                    del self.portfolio['positions'][ticker]
               
                logger.info(f"SELL {sell_size:.4f} {ticker} at {current_price:.2f}")
               
                self.portfolio['trades_history'].append({
                    'timestamp': utc_now(),
                    'ticker': ticker,
                    'action': 'SELL',
                    'size': sell_size,
                    'price': current_price,
                    'amount': sell_amount
                })
       
        # 更新总价值
        self.update_portfolio_value()
        self.save_performance()
   
    def update_portfolio_value(self):
        """更新投资组合总价值"""
        total_value = self.portfolio['cash']
       
        for ticker, position in self.portfolio['positions'].items():
            # 获取当前价格
            latest_price_doc = self.db['prices'].find_one(
                {'ticker': ticker},
                sort=[('stored_at', -1)]
            )
           
            if latest_price_doc:
                current_price = latest_price_doc.get('close', 0)
                total_value += position['size'] * current_price
       
        self.portfolio['total_value'] = total_value
       
        return total_value
   
    def save_performance(self):
        """保存性能记录"""
        perf_doc = {
            'timestamp': utc_now(),
            'total_value': self.portfolio['total_value'],
            'cash': self.portfolio['cash'],
            'positions': self.portfolio['positions'].copy(),
            'pnl': self.portfolio['total_value'] - INITIAL_CAPITAL,
            'pnl_percent': (self.portfolio['total_value'] - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
        }
       
        self.performance_db.insert_one(perf_doc)
       
        logger.info(f"Portfolio Value: ${self.portfolio['total_value']:.2f} | "
                   f"PnL: ${perf_doc['pnl']:.2f} ({perf_doc['pnl_percent']:.2f}%)")
   
    def run_trading_loop(self, tickers=['BTC-USD', 'ETH-USD', 'SOL-USD'], interval=300):
        """运行交易循环"""
        logger.info("=" * 60)
        logger.info("AI量化交易系统启动")
        logger.info(f"初始资金: ${INITIAL_CAPITAL:.2f}")
        logger.info(f"交易对: {', '.join(tickers)}")
        logger.info(f"分析间隔: {interval}秒")
        logger.info("=" * 60)
       
        cycle = 0
       
        while True:
            try:
                cycle += 1
                logger.info(f"\n{'='*60}")
                logger.info(f"交易周期 #{cycle} - {utc_now()}")
                logger.info(f"{'='*60}")
               
                for ticker in tickers:
                    # 分析并执行决策
                    decision = self.analyze_position(ticker)
                    self.execute_decision(decision)
                   
                    # 避免API限流
                    time.sleep(2)
               
                # 显示当前状态
                self.display_portfolio_status()
               
                # 等待下一个周期
                logger.info(f"\n等待 {interval} 秒后进行下一次分析...")
                time.sleep(interval)
               
            except KeyboardInterrupt:
                logger.info("\n用户停止系统")
                break
            except Exception as e:
                logger.error(f"交易循环错误: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(10)
       
        self.display_final_report()
   
    def display_portfolio_status(self):
        """显示投资组合状态"""
        logger.info("\n" + "="*60)
        logger.info("当前投资组合状态")
        logger.info("="*60)
        logger.info(f"现金: ${self.portfolio['cash']:.2f}")
        logger.info(f"总价值: ${self.portfolio['total_value']:.2f}")
        logger.info(f"总盈亏: ${self.portfolio['total_value'] - INITIAL_CAPITAL:.2f} "
                   f"({(self.portfolio['total_value'] - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100:.2f}%)")
       
        if self.portfolio['positions']:
            logger.info("\n持仓:")
            for ticker, pos in self.portfolio['positions'].items():
                logger.info(f"  {ticker}: {pos['size']:.4f} @ ${pos['entry_price']:.2f}")
        else:
            logger.info("\n当前无持仓")
       
        logger.info("="*60)
   
    def display_final_report(self):
        """显示最终报告"""
        logger.info("\n" + "="*60)
        logger.info("交易系统最终报告")
        logger.info("="*60)
       
        total_trades = len(self.portfolio['trades_history'])
        final_value = self.portfolio['total_value']
        total_pnl = final_value - INITIAL_CAPITAL
        total_return = total_pnl / INITIAL_CAPITAL * 100
       
        logger.info(f"初始资金: ${INITIAL_CAPITAL:.2f}")
        logger.info(f"最终价值: ${final_value:.2f}")
        logger.info(f"总盈亏: ${total_pnl:.2f}")
        logger.info(f"总回报率: {total_return:.2f}%")
        logger.info(f"总交易次数: {total_trades}")
       
        # AI团队表现
        logger.info("\nAI团队表现:")
        for team_name, team in [
            ('分析团队', self.analysis_team),
            ('概率团队', self.probability_team),
            ('幅度团队', self.magnitude_team)
        ]:
            avg_weight = np.mean([agent.weight for agent in team.agents])
            avg_accuracy = np.mean([agent.get_accuracy() for agent in team.agents])
            logger.info(f"  {team_name}: 平均权重={avg_weight:.2f}, 平均准确率={avg_accuracy:.2%}")
       
        logger.info("="*60)
   
    def close(self):
        """关闭连接"""
        self.client.close()
        logger.info("系统已关闭")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='AI量化交易系统')
    parser.add_argument('--model', type=str, help='指定Ollama模型')
    parser.add_argument('--interval', type=int, default=300, help='分析间隔(秒)')
    parser.add_argument('--tickers', nargs='+', default=['BTC-USD', 'ETH-USD', 'SOL-USD'],
                       help='交易对列表')
    
    args = parser.parse_args()
   
    # 创建交易系统
    system = TradingSystem()
   
    try:
        # 运行交易循环
        system.run_trading_loop(
            tickers=args.tickers,
            interval=args.interval
        )
    except KeyboardInterrupt:
        logger.info("\n用户中断程序")
    except Exception as e:
        logger.error(f"系统错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        system.close()


if __name__ == "__main__":
    main()