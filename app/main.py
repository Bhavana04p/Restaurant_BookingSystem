from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from datetime import datetime
import os

from .database import get_db, init_db
from .models import RestaurantSection, Table, Reservation
from .schemas import ReservationCreate, ReservationResponse, FAQQuery, FAQResponse
from .reservation_service import ReservationService

# RAG mode selection: "full" | "simple" | "auto" (default)
RAG_MODE = os.getenv("RAG_MODE", "auto").lower()

rag_system = None
if RAG_MODE == "simple":
    from .rag_system_simple import SimpleRestaurantRAGSystem
    rag_system = SimpleRestaurantRAGSystem()
    print("[RAG] Mode: simple (forced by RAG_MODE)")
elif RAG_MODE == "full":
    try:
        from .rag_system import RestaurantRAGSystem
        rag_system = RestaurantRAGSystem()
        print("[RAG] Mode: full (forced by RAG_MODE)")
    except Exception as e:
        from .rag_system_simple import SimpleRestaurantRAGSystem
        rag_system = SimpleRestaurantRAGSystem()
        print(f"[RAG] Mode fallback to simple due to error loading full stack: {e}")
else:  # auto
    try:
        from .rag_system import RestaurantRAGSystem
        rag_system = RestaurantRAGSystem()
        print("[RAG] Mode: full (auto)")
    except Exception as e:
        from .rag_system_simple import SimpleRestaurantRAGSystem
        rag_system = SimpleRestaurantRAGSystem()
        print(f"[RAG] Mode: simple (auto fallback, reason: {e})")
from .nlp_service import RestaurantNLPService

app = FastAPI(
    title="Restaurant Reservation Manager",
    description="AI-powered restaurant reservation system with natural language processing",
    version="1.0.0"
)

# Initialize services
nlp_service = RestaurantNLPService()

# Templates for web interface
templates = Jinja2Templates(directory="app/templates")

@app.on_event("startup")
async def startup_event():
    """Initialize database and services on startup"""
    init_db()

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Home page with reservation interface"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/reservations", response_model=ReservationResponse)
async def create_reservation(
    reservation_data: ReservationCreate,
    db: Session = Depends(get_db)
):
    """Create a new reservation"""
    service = ReservationService(db)
    
    success, message, reservation, alternatives = service.create_reservation(reservation_data)
    
    return ReservationResponse(
        success=success,
        message=message,
        reservation=reservation,
        alternatives=alternatives
    )

@app.post("/api/chatbot", response_model=FAQResponse)
async def chatbot_query(query: FAQQuery):
    """Chatbot endpoint for restaurant queries using RAG system"""
    try:
        answer, confidence = rag_system.answer_question(query.question)
        return FAQResponse(answer=answer, confidence=confidence)
    except Exception as e:
        print(f"Error in chatbot query: {e}")
        return FAQResponse(
            answer="I'm sorry, I'm having trouble processing your question right now. Please feel free to call us directly for assistance.",
            confidence=0.0
        )

@app.post("/api/faq", response_model=FAQResponse)
async def answer_faq(query: FAQQuery):
    """Answer FAQ using RAG system"""
    answer, confidence = rag_system.answer_question(query.question)
    
    return FAQResponse(
        answer=answer,
        confidence=confidence
    )

@app.get("/api/available-times")
async def get_available_times(
    date: str,
    party_size: int,
    section: str = None,
    db: Session = Depends(get_db)
):
    """Get available reservation times for a given date and party size"""
    try:
        reservation_date = datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD")
    
    service = ReservationService(db)
    available_times = service.get_available_times(reservation_date, party_size, section)
    
    return {"available_times": available_times}

@app.get("/api/sections")
async def get_sections(db: Session = Depends(get_db)):
    """Get all restaurant sections"""
    sections = db.query(RestaurantSection).filter(RestaurantSection.is_active == True).all()
    return sections

@app.get("/api/tables")
async def get_tables(section_id: int = None, db: Session = Depends(get_db)):
    """Get tables, optionally filtered by section"""
    query = db.query(Table).filter(Table.is_active == True)
    
    if section_id:
        query = query.filter(Table.section_id == section_id)
    
    tables = query.all()
    return tables

@app.delete("/api/reservations/{reservation_id}")
async def cancel_reservation(reservation_id: int, db: Session = Depends(get_db)):
    """Cancel a reservation"""
    service = ReservationService(db)
    success = service.cancel_reservation(reservation_id)
    
    if not success:
        raise HTTPException(status_code=404, detail="Reservation not found")
    
    return {"message": "Reservation cancelled successfully"}

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.get("/api/admin/customers")
async def get_all_customers(db: Session = Depends(get_db)):
    """Get all customer information and reservations (Admin endpoint)"""
    try:
        # Get all reservations with customer details
        reservations = db.query(Reservation).order_by(Reservation.created_at.desc()).all()
        
        customer_data = []
        for reservation in reservations:
            customer_data.append({
                "reservation_id": reservation.id,
                "customer_name": reservation.customer_name,
                "customer_email": reservation.customer_email,
                "customer_phone": reservation.customer_phone,
                "party_size": reservation.party_size,
                "reservation_date": reservation.reservation_date.strftime("%Y-%m-%d"),
                "reservation_time": reservation.reservation_time,
                "section_preference": reservation.section_preference,
                "status": reservation.status,
                "table_id": reservation.table_id,
                "created_at": reservation.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                "special_requests": reservation.special_requests
            })
        
        return {
            "total_customers": len(customer_data),
            "customers": customer_data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving customer data: {str(e)}")

@app.get("/api/admin/reservations")
async def get_all_reservations(db: Session = Depends(get_db)):
    """Get all reservations with table information (Admin endpoint)"""
    try:
        # Get all reservations with table and section details
        reservations = db.query(Reservation).join(Table, isouter=True).join(RestaurantSection, isouter=True).order_by(Reservation.created_at.desc()).all()
        
        reservation_data = []
        for reservation in reservations:
            reservation_info = {
                "id": reservation.id,
                "customer_name": reservation.customer_name,
                "customer_email": reservation.customer_email,
                "party_size": reservation.party_size,
                "date": reservation.reservation_date.strftime("%Y-%m-%d"),
                "time": reservation.reservation_time,
                "status": reservation.status,
                "created_at": reservation.created_at.strftime("%Y-%m-%d %H:%M:%S")
            }
            
            if reservation.table:
                reservation_info.update({
                    "table_number": reservation.table.table_number,
                    "table_capacity": reservation.table.capacity,
                    "section_name": reservation.table.section.name
                })
            else:
                reservation_info.update({
                    "table_number": "Not assigned",
                    "table_capacity": "N/A",
                    "section_name": reservation.section_preference or "Any"
                })
            
            reservation_data.append(reservation_info)
        
        return {
            "total_reservations": len(reservation_data),
            "reservations": reservation_data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving reservation data: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
