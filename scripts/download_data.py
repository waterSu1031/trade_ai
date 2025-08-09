#!/usr/bin/env python
"""
데이터 다운로드 스크립트
여러 종목의 과거 데이터를 다운로드하여 저장
"""

import argparse
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import yfinance as yf
from typing import List, Optional
import logging

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def download_stock_data(
    symbol: str,
    start_date: str,
    end_date: str,
    interval: str = '1d',
    output_dir: Path = Path('./data/raw')
) -> Optional[pd.DataFrame]:
    """단일 종목 데이터 다운로드"""
    try:
        logger.info(f"Downloading {symbol} from {start_date} to {end_date}")
        
        # 데이터 다운로드
        data = yf.download(
            symbol,
            start=start_date,
            end=end_date,
            interval=interval,
            progress=False
        )
        
        if data.empty:
            logger.warning(f"No data found for {symbol}")
            return None
            
        # 디렉토리 생성
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 파일명 생성
        filename = f"{symbol}_{interval}_{start_date}_{end_date}.csv"
        filepath = output_dir / filename
        
        # 저장
        data.to_csv(filepath)
        logger.info(f"Saved {symbol} data to {filepath}")
        
        return data
        
    except Exception as e:
        logger.error(f"Error downloading {symbol}: {e}")
        return None


def download_multiple_stocks(
    symbols: List[str],
    start_date: str,
    end_date: str,
    interval: str = '1d',
    output_dir: Path = Path('./data/raw')
) -> Dict[str, pd.DataFrame]:
    """여러 종목 데이터 다운로드"""
    results = {}
    
    for symbol in symbols:
        data = download_stock_data(
            symbol, start_date, end_date, interval, output_dir
        )
        if data is not None:
            results[symbol] = data
            
    logger.info(f"Downloaded {len(results)}/{len(symbols)} symbols successfully")
    
    return results


def main():
    """main 함수"""
    parser = argparse.ArgumentParser(description='Download stock market data')
    
    parser.add_argument(
        'symbols',
        nargs='+',
        help='Stock symbols to download (e.g., AAPL GOOGL MSFT)'
    )
    parser.add_argument(
        '--start-date',
        type=str,
        help='Start date (YYYY-MM-DD)',
        default=(datetime.now() - timedelta(days=365*2)).strftime('%Y-%m-%d')
    )
    parser.add_argument(
        '--end-date',
        type=str,
        help='End date (YYYY-MM-DD)',
        default=datetime.now().strftime('%Y-%m-%d')
    )
    parser.add_argument(
        '--interval',
        type=str,
        default='1d',
        choices=['1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo'],
        help='Data interval'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./data/raw',
        help='Output directory'
    )
    parser.add_argument(
        '--popular',
        action='store_true',
        help='Download popular stocks (predefined list)'
    )
    
    args = parser.parse_args()
    
    # 인기 종목 리스트
    if args.popular:
        popular_symbols = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA',
            'JPM', 'V', 'JNJ', 'WMT', 'PG', 'UNH', 'HD', 'MA',
            'DIS', 'BAC', 'ADBE', 'CRM', 'NFLX', 'PFE', 'CMCSA',
            'INTC', 'VZ', 'T', 'PEP', 'TMO', 'CSCO', 'ABT', 'NKE'
        ]
        symbols = popular_symbols
    else:
        symbols = args.symbols
        
    # 다운로드 실행
    logger.info(f"Starting download for {len(symbols)} symbols")
    
    results = download_multiple_stocks(
        symbols=symbols,
        start_date=args.start_date,
        end_date=args.end_date,
        interval=args.interval,
        output_dir=Path(args.output_dir)
    )
    
    # 요약 출력
    print("\n=== Download Summary ===")
    print(f"Total symbols requested: {len(symbols)}")
    print(f"Successfully downloaded: {len(results)}")
    
    if len(results) < len(symbols):
        failed = set(symbols) - set(results.keys())
        print(f"Failed symbols: {', '.join(failed)}")
        
    print(f"\nData saved to: {args.output_dir}")
    
    # 통계 정보
    if results:
        print("\n=== Data Statistics ===")
        for symbol, data in results.items():
            print(f"{symbol}: {len(data)} rows, from {data.index[0]} to {data.index[-1]}")


if __name__ == '__main__':
    main()