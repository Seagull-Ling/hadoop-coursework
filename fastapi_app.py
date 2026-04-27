#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FastAPI Web Application for E-commerce Order Analysis
电商订单分析FastAPI网页应用
"""

import os
import sys
import io
import json
import uuid
import tempfile
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager

import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Form, Query
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import uvicorn

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent / "src"))

try:
    from src.data_utils import DataProcessor
    from src.analysis import OrderAnalyzer
    from src.visualization import DataVisualizer
    from config import *
except ImportError as e:
    print(f"Import error: {e}")
    traceback.print_exc()
    raise

session_data: Dict[str, Dict] = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Application starting up...")
    yield
    session_data.clear()
    print("Application shutting down...")

app = FastAPI(
    title="电商订单数据分析平台",
    description="E-commerce Order Analysis Platform based on FastAPI",
    version="1.0.0",
    lifespan=lifespan
)

STATIC_DIR = Path(__file__).parent / "static"
TEMPLATES_DIR = Path(__file__).parent / "templates"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

class AnalysisRequest(BaseModel):
    session_id: str
    use_date_filter: bool = False
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    show_basic_stats: bool = True
    show_time_analysis: bool = True
    show_customer_analysis: bool = True
    show_product_analysis: bool = True

class ComparisonRequest(BaseModel):
    session_id: str
    dimensions: List[str] = ["time", "region", "category"]
    metrics: List[str] = ["total_revenue", "order_count", "avg_order_value", "customer_count"]

class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if obj is None:
            return None
        
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        
        if isinstance(obj, (pd.Series, pd.Index)):
            return obj.tolist()
        
        if isinstance(obj, pd.Timestamp):
            return obj.strftime('%Y-%m-%d')
        
        if isinstance(obj, np.datetime64):
            return str(obj)
        
        if isinstance(obj, np.bool_):
            return bool(obj)
        
        if pd.isna(obj):
            return None
        
        if isinstance(obj, np.integer):
            return int(obj)
        
        if isinstance(obj, np.floating):
            return float(obj)
        
        if isinstance(obj, (np.int8, np.int16, np.int32, np.int64,
                          np.uint8, np.uint16, np.uint32, np.uint64)):
            return int(obj)
        
        if isinstance(obj, (np.float16, np.float32, np.float64)):
            return float(obj)
        
        if isinstance(obj, np.generic):
            try:
                return obj.item()
            except (ValueError, AttributeError):
                pass
        
        if hasattr(obj, 'dtype'):
            try:
                return obj.item()
            except (ValueError, AttributeError):
                try:
                    return int(obj)
                except (ValueError, TypeError):
                    try:
                        return float(obj)
                    except (ValueError, TypeError):
                        return str(obj)
        
        if isinstance(obj, dict):
            return {k: self.default(v) for k, v in obj.items()}
        
        if isinstance(obj, list):
            return [self.default(item) for item in obj]
        
        if isinstance(obj, tuple):
            return tuple(self.default(item) for item in obj)
        
        return super().default(obj)


def convert_numpy_types(obj):
    if isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_types(item) for item in obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (pd.Series, pd.Index)):
        return obj.tolist()
    elif isinstance(obj, pd.Timestamp):
        return obj.strftime('%Y-%m-%d')
    elif isinstance(obj, np.datetime64):
        return str(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif pd.isna(obj):
        return None
    elif isinstance(obj, (np.integer, np.int8, np.int16, np.int32, np.int64,
                          np.uint8, np.uint16, np.uint32, np.uint64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float16, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.generic):
        try:
            return obj.item()
        except (ValueError, AttributeError):
            pass
    elif hasattr(obj, 'dtype'):
        try:
            return obj.item()
        except (ValueError, AttributeError):
            try:
                return int(obj)
            except (ValueError, TypeError):
                try:
                    return float(obj)
                except (ValueError, TypeError):
                    return str(obj)
    return obj


def deep_convert(obj):
    if isinstance(obj, dict):
        result = {}
        for k, v in obj.items():
            try:
                result[k] = deep_convert(v)
            except Exception as e:
                print(f"Error converting key {k}: {e}, type: {type(v)}")
                result[k] = str(v)
        return result
    elif isinstance(obj, list):
        result = []
        for i, item in enumerate(obj):
            try:
                result.append(deep_convert(item))
            except Exception as e:
                print(f"Error converting list item {i}: {e}, type: {type(item)}")
                result.append(str(item))
        return result
    elif isinstance(obj, tuple):
        return tuple(deep_convert(list(obj)))
    else:
        converted = convert_numpy_types(obj)
        return converted


def safe_json_serialize(obj):
    try:
        converted = deep_convert(obj)
        json.dumps(converted, cls=NumpyJSONEncoder)
        return converted
    except Exception as e:
        print(f"Serialization error: {e}")
        try:
            json_str = json.dumps(obj, cls=NumpyJSONEncoder, ensure_ascii=False)
            return json.loads(json_str)
        except Exception as e2:
            print(f"Second serialization attempt failed: {e2}")
            return str(obj)

def generate_session_id() -> str:
    return str(uuid.uuid4())

def get_session(session_id: str) -> Optional[Dict]:
    return session_data.get(session_id)

def set_session(session_id: str, data: Dict):
    session_data[session_id] = data

def load_sample_data_internal() -> pd.DataFrame:
    processor = DataProcessor()
    
    sample_file = DATA_DIR / "raw" / "sample_orders.csv"
    if not sample_file.exists():
        print(f"Generating sample data at {sample_file}")
        processor.generate_sample_data(output_file=sample_file)
    
    print(f"Loading data from {sample_file}")
    df = processor.load_data(sample_file)
    print(f"Loaded {len(df)} rows")
    
    cleaned_df = processor.clean_data(df)
    print(f"Cleaned to {len(cleaned_df)} rows")
    print(f"Columns: {cleaned_df.columns.tolist()}")
    
    return cleaned_df

def apply_date_filter(df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    df_filtered = df.copy()
    
    if 'order_date' not in df_filtered.columns:
        return df_filtered
    
    df_filtered['order_date'] = pd.to_datetime(df_filtered['order_date'])
    
    try:
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        
        df_filtered = df_filtered[
            (df_filtered['order_date'] >= start_dt) & 
            (df_filtered['order_date'] <= end_dt)
        ]
    except Exception as e:
        print(f"Date filter error: {e}")
        return df
    
    return df_filtered

def get_data_overview(df: pd.DataFrame) -> Dict:
    try:
        total_orders = int(len(df))
        
        total_revenue = 0.0
        avg_order_value = 0.0
        if 'total_amount' in df.columns:
            revenue_sum = df['total_amount'].sum()
            revenue_mean = df['total_amount'].mean()
            total_revenue = float(revenue_sum) if pd.notna(revenue_sum) else 0.0
            avg_order_value = float(revenue_mean) if pd.notna(revenue_mean) else 0.0
        
        total_customers = 0
        if 'customer_id' in df.columns:
            unique_customers = df['customer_id'].nunique()
            total_customers = int(unique_customers)
        
        overview = {
            "total_orders": total_orders,
            "total_revenue": total_revenue,
            "avg_order_value": avg_order_value,
            "total_customers": total_customers,
            "date_range": {
                "min": None,
                "max": None
            }
        }
        
        if 'order_date' in df.columns and not df.empty:
            try:
                min_date = df['order_date'].min()
                max_date = df['order_date'].max()
                if isinstance(min_date, pd.Timestamp):
                    overview['date_range']['min'] = min_date.strftime('%Y-%m-%d')
                    overview['date_range']['max'] = max_date.strftime('%Y-%m-%d')
            except Exception as e:
                print(f"Date range error: {e}")
        
        print(f"Generated overview: total_orders={overview['total_orders']}, type={type(overview['total_orders'])}")
        print(f"total_revenue={overview['total_revenue']}, type={type(overview['total_revenue'])}")
        print(f"avg_order_value={overview['avg_order_value']}, type={type(overview['avg_order_value'])}")
        print(f"total_customers={overview['total_customers']}, type={type(overview['total_customers'])}")
        
        return overview
    except Exception as e:
        print(f"Error in get_data_overview: {e}")
        traceback.print_exc()
        return {
            "total_orders": 0,
            "total_revenue": 0.0,
            "avg_order_value": 0.0,
            "total_customers": 0,
            "date_range": {"min": None, "max": None}
        }

def create_charts_json(df: pd.DataFrame) -> Dict:
    charts = {}
    
    try:
        if 'order_date' in df.columns:
            daily_sales = df.groupby('order_date').agg({
                'total_amount': 'sum',
                'order_id': 'count'
            }).reset_index()
            daily_sales.columns = ['date', 'revenue', 'orders']
            
            daily_sales['date'] = pd.to_datetime(daily_sales['date']).dt.strftime('%Y-%m-%d')
            
            charts['daily_trend'] = {
                'dates': daily_sales['date'].tolist(),
                'revenues': [float(x) for x in daily_sales['revenue'].tolist()],
                'orders': [int(x) for x in daily_sales['orders'].tolist()]
            }
            
            df_copy = df.copy()
            df_copy['order_date'] = pd.to_datetime(df_copy['order_date'])
            monthly_sales = df_copy.groupby(df_copy['order_date'].dt.to_period('M')).agg({
                'total_amount': 'sum',
                'order_id': 'count'
            }).reset_index()
            monthly_sales['month'] = monthly_sales['order_date'].astype(str)
            
            charts['monthly_trend'] = {
                'months': monthly_sales['month'].tolist(),
                'revenues': [float(x) for x in monthly_sales['total_amount'].tolist()],
                'orders': [int(x) for x in monthly_sales['order_id'].tolist()]
            }
    except Exception as e:
        print(f"Error in time charts: {e}")
        traceback.print_exc()
    
    try:
        if 'product_category' in df.columns:
            category_stats = df.groupby('product_category').agg({
                'total_amount': 'sum',
                'order_id': 'count',
                'quantity': 'sum'
            }).reset_index()
            category_stats.columns = ['category', 'revenue', 'orders', 'quantity']
            category_stats = category_stats.sort_values('revenue', ascending=False)
            
            charts['category_distribution'] = {
                'categories': category_stats['category'].tolist(),
                'revenues': [float(x) for x in category_stats['revenue'].tolist()],
                'orders': [int(x) for x in category_stats['orders'].tolist()]
            }
    except Exception as e:
        print(f"Error in category charts: {e}")
        traceback.print_exc()
    
    try:
        if 'age_group' in df.columns:
            age_analysis = df.groupby('age_group').agg({
                'total_amount': ['sum', 'mean'],
                'customer_id': 'nunique'
            }).reset_index()
            age_analysis.columns = ['age_group', 'total_revenue', 'avg_order_value', 'customer_count']
            
            charts['customer_age'] = {
                'age_groups': [str(x) for x in age_analysis['age_group'].tolist()],
                'total_revenues': [float(x) for x in age_analysis['total_revenue'].tolist()],
                'customer_counts': [int(x) for x in age_analysis['customer_count'].tolist()],
                'avg_order_values': [float(x) for x in age_analysis['avg_order_value'].tolist()]
            }
    except Exception as e:
        print(f"Error in customer age charts: {e}")
        traceback.print_exc()
    
    try:
        if 'product_name' in df.columns:
            top_products = df.groupby('product_name').agg({
                'total_amount': 'sum',
                'quantity': 'sum',
                'order_id': 'count'
            }).reset_index().sort_values('total_amount', ascending=False).head(10)
            
            charts['top_products'] = {
                'product_names': top_products['product_name'].tolist(),
                'revenues': [float(x) for x in top_products['total_amount'].tolist()],
                'quantities': [int(x) for x in top_products['quantity'].tolist()],
                'orders': [int(x) for x in top_products['order_id'].tolist()]
            }
    except Exception as e:
        print(f"Error in top products charts: {e}")
        traceback.print_exc()
    
    return charts

def perform_multidimensional_comparison(df: pd.DataFrame, dimensions: List[str], metrics: List[str]) -> Dict:
    result = {
        "summary": {},
        "by_dimension": {},
        "charts_data": {}
    }
    
    try:
        df_copy = df.copy()
        
        if 'order_date' not in df_copy.columns:
            df_copy['order_date'] = pd.to_datetime('today')
        
        df_copy['order_month'] = df_copy['order_date'].dt.month.astype(str)
        df_copy['order_quarter'] = 'Q' + df_copy['order_date'].dt.quarter.astype(str)
        
        if 'customer_city' not in df_copy.columns:
            df_copy['customer_city'] = 'Unknown'
        
        if 'product_category' not in df_copy.columns:
            df_copy['product_category'] = 'Unknown'
        
        metric_mapping = {
            "total_revenue": ('total_amount', 'sum'),
            "order_count": ('order_id', 'count'),
            "avg_order_value": ('total_amount', 'mean'),
            "customer_count": ('customer_id', 'nunique')
        }
        
        active_metrics = {}
        for metric in metrics:
            if metric in metric_mapping:
                col, agg = metric_mapping[metric]
                if col in df_copy.columns:
                    active_metrics[metric] = (col, agg)
        
        result["summary"] = {
            "dimensions": dimensions,
            "metrics": metrics,
            "total_records": int(len(df_copy))
        }
        
        result["by_dimension"] = {}
        result["charts_data"] = {}
        
        if "time" in dimensions:
            try:
                monthly_group = df_copy.groupby('order_month')
                monthly_stats = pd.DataFrame()
                
                for metric, (col, agg) in active_metrics.items():
                    if agg == 'sum':
                        monthly_stats[metric] = monthly_group[col].sum()
                    elif agg == 'count':
                        monthly_stats[metric] = monthly_group[col].count()
                    elif agg == 'mean':
                        monthly_stats[metric] = monthly_group[col].mean()
                    elif agg == 'nunique':
                        monthly_stats[metric] = monthly_group[col].nunique()
                
                monthly_stats = monthly_stats.reset_index()
                monthly_stats = monthly_stats.rename(columns={'order_month': 'month'})
                
                quarterly_group = df_copy.groupby('order_quarter')
                quarterly_stats = pd.DataFrame()
                
                for metric, (col, agg) in active_metrics.items():
                    if agg == 'sum':
                        quarterly_stats[metric] = quarterly_group[col].sum()
                    elif agg == 'count':
                        quarterly_stats[metric] = quarterly_group[col].count()
                    elif agg == 'mean':
                        quarterly_stats[metric] = quarterly_group[col].mean()
                    elif agg == 'nunique':
                        quarterly_stats[metric] = quarterly_group[col].nunique()
                
                quarterly_stats = quarterly_stats.reset_index()
                quarterly_stats = quarterly_stats.rename(columns={'order_quarter': 'quarter'})
                
                result["by_dimension"]["time"] = {
                    "monthly": convert_numpy_types(monthly_stats.to_dict('records')),
                    "quarterly": convert_numpy_types(quarterly_stats.to_dict('records'))
                }
                
                result["charts_data"]["time"] = {
                    "months": monthly_stats['month'].tolist(),
                    "monthly_data": {metric: [float(x) if pd.notna(x) else 0 for x in monthly_stats[metric].tolist()] for metric in active_metrics.keys()},
                    "quarters": quarterly_stats['quarter'].tolist(),
                    "quarterly_data": {metric: [float(x) if pd.notna(x) else 0 for x in quarterly_stats[metric].tolist()] for metric in active_metrics.keys()}
                }
            except Exception as e:
                print(f"Error in time dimension: {e}")
                traceback.print_exc()
        
        if "region" in dimensions:
            try:
                city_group = df_copy.groupby('customer_city')
                city_stats = pd.DataFrame()
                
                for metric, (col, agg) in active_metrics.items():
                    if agg == 'sum':
                        city_stats[metric] = city_group[col].sum()
                    elif agg == 'count':
                        city_stats[metric] = city_group[col].count()
                    elif agg == 'mean':
                        city_stats[metric] = city_group[col].mean()
                    elif agg == 'nunique':
                        city_stats[metric] = city_group[col].nunique()
                
                city_stats = city_stats.reset_index()
                city_stats = city_stats.rename(columns={'customer_city': 'city'})
                city_stats = city_stats.sort_values('total_revenue' if 'total_revenue' in city_stats.columns else list(active_metrics.keys())[0], ascending=False)
                
                result["by_dimension"]["region"] = {
                    "by_city": convert_numpy_types(city_stats.to_dict('records'))
                }
                
                result["charts_data"]["region"] = {
                    "cities": city_stats['city'].tolist(),
                    "city_data": {metric: [float(x) if pd.notna(x) else 0 for x in city_stats[metric].tolist()] for metric in active_metrics.keys()}
                }
            except Exception as e:
                print(f"Error in region dimension: {e}")
                traceback.print_exc()
        
        if "category" in dimensions:
            try:
                category_group = df_copy.groupby('product_category')
                category_stats = pd.DataFrame()
                
                for metric, (col, agg) in active_metrics.items():
                    if agg == 'sum':
                        category_stats[metric] = category_group[col].sum()
                    elif agg == 'count':
                        category_stats[metric] = category_group[col].count()
                    elif agg == 'mean':
                        category_stats[metric] = category_group[col].mean()
                    elif agg == 'nunique':
                        category_stats[metric] = category_group[col].nunique()
                
                category_stats = category_stats.reset_index()
                category_stats = category_stats.rename(columns={'product_category': 'category'})
                category_stats = category_stats.sort_values('total_revenue' if 'total_revenue' in category_stats.columns else list(active_metrics.keys())[0], ascending=False)
                
                result["by_dimension"]["category"] = {
                    "by_category": convert_numpy_types(category_stats.to_dict('records'))
                }
                
                result["charts_data"]["category"] = {
                    "categories": category_stats['category'].tolist(),
                    "category_data": {metric: [float(x) if pd.notna(x) else 0 for x in category_stats[metric].tolist()] for metric in active_metrics.keys()}
                }
            except Exception as e:
                print(f"Error in category dimension: {e}")
                traceback.print_exc()
        
    except Exception as e:
        print(f"Error in multidimensional comparison: {e}")
        traceback.print_exc()
    
    return convert_numpy_types(result)

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    session_id = generate_session_id()
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "session_id": session_id
        }
    )

@app.post("/api/load-sample")
async def load_sample_data_endpoint():
    try:
        print("Loading sample data...")
        session_id = generate_session_id()
        
        df = load_sample_data_internal()
        
        set_session(session_id, {
            "df": df,
            "original_df": df.copy(),
            "data_source": "sample"
        })
        
        overview = get_data_overview(df)
        print(f"Data overview: {overview}")
        
        response_data = {
            "success": True,
            "session_id": session_id,
            "overview": overview,
            "message": f"成功加载 {len(df)} 条订单记录"
        }
        
        safe_response = safe_json_serialize(response_data)
        print(f"Safe response overview: {safe_response.get('overview')}")
        
        return JSONResponse(safe_response)
        
    except Exception as e:
        print(f"Error loading sample data: {e}")
        traceback.print_exc()
        return JSONResponse({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }, status_code=500)

@app.post("/api/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    try:
        session_id = generate_session_id()
        
        if not file.filename.endswith('.csv'):
            return JSONResponse({
                "success": False,
                "error": "请上传CSV文件"
            }, status_code=400)
        
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        processor = DataProcessor()
        cleaned_df = processor.clean_data(df)
        
        set_session(session_id, {
            "df": cleaned_df,
            "original_df": cleaned_df.copy(),
            "data_source": "upload"
        })
        
        overview = get_data_overview(cleaned_df)
        
        response_data = {
            "success": True,
            "session_id": session_id,
            "overview": overview,
            "message": f"成功加载 {len(cleaned_df)} 条订单记录"
        }
        
        safe_response = safe_json_serialize(response_data)
        print(f"Safe response overview: {safe_response.get('overview')}")
        
        return JSONResponse(safe_response)
        
    except Exception as e:
        print(f"Error uploading CSV: {e}")
        traceback.print_exc()
        return JSONResponse({
            "success": False,
            "error": str(e)
        }, status_code=500)

@app.post("/api/analyze")
async def analyze_data(request: AnalysisRequest):
    try:
        print(f"Analyze request: {request}")
        
        session = get_session(request.session_id)
        
        if not session:
            return JSONResponse({
                "success": False,
                "error": "会话不存在，请重新加载数据"
            }, status_code=404)
        
        df = session['original_df'].copy()
        print(f"Original data shape: {df.shape}")
        
        if request.use_date_filter and request.start_date and request.end_date:
            df = apply_date_filter(df, request.start_date, request.end_date)
            print(f"Filtered data shape: {df.shape}")
        
        if df.empty:
            return JSONResponse({
                "success": False,
                "error": "筛选后数据为空，请调整筛选条件"
            }, status_code=400)
        
        set_session(request.session_id, {
            **session,
            "df": df
        })
        
        overview = get_data_overview(df)
        print(f"Overview: {overview}")
        
        analyzer = OrderAnalyzer(df)
        charts = create_charts_json(df)
        
        result = {
            "success": True,
            "overview": overview,
            "charts": charts
        }
        
        if request.show_basic_stats:
            try:
                basic_stats = analyzer.basic_statistics()
                result["basic_stats"] = convert_numpy_types(basic_stats)
                print("Basic stats computed successfully")
            except Exception as e:
                print(f"Error in basic_stats: {e}")
                traceback.print_exc()
        
        if request.show_time_analysis:
            try:
                time_analysis = analyzer.time_series_analysis()
                result["time_analysis"] = convert_numpy_types(time_analysis)
                print("Time analysis computed successfully")
            except Exception as e:
                print(f"Error in time_analysis: {e}")
                traceback.print_exc()
        
        if request.show_customer_analysis:
            try:
                customer_analysis = analyzer.customer_analysis()
                result["customer_analysis"] = convert_numpy_types(customer_analysis)
                print("Customer analysis computed successfully")
            except Exception as e:
                print(f"Error in customer_analysis: {e}")
                traceback.print_exc()
        
        if request.show_product_analysis:
            try:
                product_analysis = analyzer.product_analysis()
                result["product_analysis"] = convert_numpy_types(product_analysis)
                print("Product analysis computed successfully")
            except Exception as e:
                print(f"Error in product_analysis: {e}")
                traceback.print_exc()
        
        safe_result = safe_json_serialize(result)
        return JSONResponse(safe_result)
        
    except Exception as e:
        print(f"Error in analyze endpoint: {e}")
        traceback.print_exc()
        return JSONResponse({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }, status_code=500)

@app.post("/api/compare")
async def compare_data(request: ComparisonRequest):
    try:
        print(f"Compare request: {request}")
        
        session = get_session(request.session_id)
        
        if not session:
            return JSONResponse({
                "success": False,
                "error": "会话不存在，请重新加载数据"
            }, status_code=404)
        
        df = session['df'].copy()
        print(f"Data for comparison: {df.shape}")
        
        comparison_result = perform_multidimensional_comparison(
            df, 
            request.dimensions, 
            request.metrics
        )
        
        print("Comparison completed successfully")
        
        response_data = {
            "success": True,
            "comparison": comparison_result
        }
        
        safe_response = safe_json_serialize(response_data)
        return JSONResponse(safe_response)
        
    except Exception as e:
        print(f"Error in compare endpoint: {e}")
        traceback.print_exc()
        return JSONResponse({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }, status_code=500)

@app.get("/api/download-processed/{session_id}")
async def download_processed(session_id: str):
    session = get_session(session_id)
    
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    
    try:
        df = session['df']
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            df.to_csv(f.name, index=False, encoding='utf-8')
            temp_path = Path(f.name)
        
        filename = f"processed_orders_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        return FileResponse(
            path=temp_path,
            media_type='text/csv',
            filename=filename
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/download-summary/{session_id}")
async def download_summary(session_id: str):
    session = get_session(session_id)
    
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    
    try:
        df = session['df']
        overview = get_data_overview(df)
        
        summary = {
            "分析时间": datetime.now().isoformat(),
            "数据记录数": len(df),
            "分析期间": f"{overview['date_range']['min']} 到 {overview['date_range']['max']}",
            "总销售额": overview['total_revenue'],
            "平均订单价值": overview['avg_order_value'],
            "客户数量": overview['total_customers']
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
            temp_path = Path(f.name)
        
        filename = f"analysis_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        return FileResponse(
            path=temp_path,
            media_type='application/json',
            filename=filename
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

if __name__ == "__main__":
    print("Starting FastAPI server...")
    uvicorn.run(
        "fastapi_app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
