import asyncio
import json
from typing import Dict, Any, Set, Optional
from datetime import datetime
import websockets
from websockets.server import WebSocketServerProtocol
import logging


class WebSocketManager:
    """웹소켓 연결 관리"""
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        self.connections: Set[WebSocketServerProtocol] = set()
        self.subscriptions: Dict[str, Set[WebSocketServerProtocol]] = {}
        self.logger = logging.getLogger(__name__)
        
    async def connect(self, websocket: WebSocketServerProtocol):
        """새 연결 추가"""
        self.connections.add(websocket)
        self.logger.info(f"New connection: {websocket.remote_address}")
        
        # 환영 메시지
        await websocket.send(json.dumps({
            "type": "connection",
            "status": "connected",
            "timestamp": datetime.now().isoformat()
        }))
        
    async def disconnect(self, websocket: WebSocketServerProtocol):
        """연결 제거"""
        self.connections.discard(websocket)
        
        # 구독 제거
        for topic in list(self.subscriptions.keys()):
            self.subscriptions[topic].discard(websocket)
            if not self.subscriptions[topic]:
                del self.subscriptions[topic]
                
        self.logger.info(f"Disconnected: {websocket.remote_address}")
        
    async def subscribe(self, websocket: WebSocketServerProtocol, topic: str):
        """토픽 구독"""
        if topic not in self.subscriptions:
            self.subscriptions[topic] = set()
            
        self.subscriptions[topic].add(websocket)
        
        await websocket.send(json.dumps({
            "type": "subscription",
            "topic": topic,
            "status": "subscribed",
            "timestamp": datetime.now().isoformat()
        }))
        
    async def unsubscribe(self, websocket: WebSocketServerProtocol, topic: str):
        """토픽 구독 취소"""
        if topic in self.subscriptions:
            self.subscriptions[topic].discard(websocket)
            
        await websocket.send(json.dumps({
            "type": "subscription",
            "topic": topic,
            "status": "unsubscribed",
            "timestamp": datetime.now().isoformat()
        }))
        
    async def broadcast(self, topic: str, data: Dict[str, Any]):
        """특정 토픽 구독자들에게 브로드캐스트"""
        if topic not in self.subscriptions:
            return
            
        message = json.dumps({
            "type": "data",
            "topic": topic,
            "data": data,
            "timestamp": datetime.now().isoformat()
        })
        
        # 끊어진 연결 저장
        dead_connections = set()
        
        for websocket in self.subscriptions[topic]:
            try:
                await websocket.send(message)
            except websockets.exceptions.ConnectionClosed:
                dead_connections.add(websocket)
                
        # 끊어진 연결 제거
        for websocket in dead_connections:
            await self.disconnect(websocket)


class PredictionBroadcaster:
    """예측 결과 브로드캐스터"""
    
    def __init__(self, manager: WebSocketManager):
        """내부 헬퍼 메서드"""
        self.manager = manager
        self.running = False
        
    async def start(self):
        """브로드캐스팅 시작"""
        self.running = True
        
        while self.running:
            # TODO: 실제 예측 데이터 가져오기
            predictions = self._get_latest_predictions()
            
            # 예측 브로드캐스트
            await self.manager.broadcast("predictions", predictions)
            
            # 1초 대기
            await asyncio.sleep(1)
            
    def stop(self):
        """브로드캐스팅 중지"""
        self.running = False
        
    def _get_latest_predictions(self) -> Dict[str, Any]:
        """최신 예측 데이터 (더미)"""
        return {
            "AAPL": {
                "current": 150.0,
                "predicted": 151.5,
                "confidence": 0.85,
                "direction": "up"
            },
            "GOOGL": {
                "current": 2800.0,
                "predicted": 2785.0,
                "confidence": 0.72,
                "direction": "down"
            },
            "TSLA": {
                "current": 250.0,
                "predicted": 255.0,
                "confidence": 0.68,
                "direction": "up"
            }
        }


class MarketDataBroadcaster:
    """시장 데이터 브로드캐스터"""
    
    def __init__(self, manager: WebSocketManager):
        """내부 헬퍼 메서드"""
        self.manager = manager
        self.running = False
        
    async def start(self):
        """브로드캐스팅 시작"""
        self.running = True
        
        while self.running:
            # TODO: 실제 시장 데이터 가져오기
            market_data = self._get_market_data()
            
            # 시장 데이터 브로드캐스트
            await self.manager.broadcast("market", market_data)
            
            # 5초 대기
            await asyncio.sleep(5)
            
    def stop(self):
        """브로드캐스팅 중지"""
        self.running = False
        
    def _get_market_data(self) -> Dict[str, Any]:
        """시장 데이터 (더미)"""
        import random
        
        return {
            "indices": {
                "SPY": 450.0 + random.uniform(-5, 5),
                "QQQ": 380.0 + random.uniform(-4, 4),
                "DIA": 350.0 + random.uniform(-3, 3)
            },
            "vix": 15.0 + random.uniform(-2, 2),
            "volume": random.randint(80000000, 120000000),
            "advances": random.randint(1200, 1800),
            "declines": random.randint(1200, 1800)
        }


async def handle_client(websocket: WebSocketServerProtocol, path: str, manager: WebSocketManager):
    """클라이언트 핸들러"""
    await manager.connect(websocket)
    
    try:
        async for message in websocket:
            try:
                data = json.loads(message)
                
                if data["type"] == "subscribe":
                    await manager.subscribe(websocket, data["topic"])
                    
                elif data["type"] == "unsubscribe":
                    await manager.unsubscribe(websocket, data["topic"])
                    
                elif data["type"] == "ping":
                    await websocket.send(json.dumps({
                        "type": "pong",
                        "timestamp": datetime.now().isoformat()
                    }))
                    
            except json.JSONDecodeError:
                await websocket.send(json.dumps({
                    "type": "error",
                    "message": "Invalid JSON",
                    "timestamp": datetime.now().isoformat()
                }))
                
    except websockets.exceptions.ConnectionClosed:
        pass
        
    finally:
        await manager.disconnect(websocket)


async def start_websocket_server(host: str = "localhost", port: int = 8001):
    """웹소켓 서버 시작"""
    manager = WebSocketManager()
    
    # 브로드캐스터 시작
    prediction_broadcaster = PredictionBroadcaster(manager)
    market_broadcaster = MarketDataBroadcaster(manager)
    
    # 비동기 태스크 시작
    asyncio.create_task(prediction_broadcaster.start())
    asyncio.create_task(market_broadcaster.start())
    
    # 서버 시작
    async with websockets.serve(
        lambda ws, path: handle_client(ws, path, manager),
        host,
        port
    ):
        print(f"WebSocket server started at ws://{host}:{port}")
        await asyncio.Future()  # 무한 대기


if __name__ == "__main__":
    asyncio.run(start_websocket_server())