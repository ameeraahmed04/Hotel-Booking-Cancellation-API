from fastapi import FastAPI 
from pydantic import BaseModel
from enum import Enum 
import pickle
import numpy as np 

app = FastAPI()

with open("model.pkl","rb") as f:
    model = pickle.load(f)

with open("encoders.pkl","rb") as f:
    encoders = pickle.load(f)


#ENUMS FOR DROPDOWNS

class HotelType(str,Enum):
    resort_hotel = "Resort Hotel"
    city_hotel = "City Hotel"

class MealType(str,Enum):
    bb = "BB"
    hb = "HB"
    fb = "FB"
    sc = "SC"

class MarketSegment(str,Enum):
    aviation = "Aviation"
    complementary = "Complementary"
    corporate = "Corporate"
    direct = "Direct"
    groups = "Groups"
    offline_ta_to = "Offline TA/TO"
    online_ta = "Online TA"

class DistributionChannel(str,Enum):
    corporate = "Corporate"
    direct = "Direct"
    gds = "GDS"
    ta_to = "TA/TO"


class ReservedRoomType(str,Enum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"
    F = "F"
    G = "G"

class AssignedRoomType(str,Enum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"
    F = "F"
    G = "G"

class DepositType(str,Enum):
    no_deposit = "No Deposit"
    non_refund = "Non Refund"
    refundable = "Refundable"

class CustomerType(str,Enum):
    transient = "Transient"
    contract = "Contract"
    transient_party = "Transient Party"
    group = "Group"

class RepeatedGuest(str,Enum):
    yes = "Yes"
    no = "No"


#INPUT SCHEMA

class BookingInput(BaseModel):
    hotel : HotelType
    lead_time : int
    arrival_date_month : int
    meal : MealType
    country : str
    market_segment : MarketSegment
    distribution_channel : DistributionChannel
    is_repeated_guest : RepeatedGuest
    previous_cancellations : int 
    previous_bookings_not_canceled : int 
    reserved_room_type : ReservedRoomType
    assigned_room_type : AssignedRoomType
    booking_changes : int 
    deposit_type : DepositType
    customer_type : CustomerType
    adr : float 
    required_car_parking_spaces : int
    total_of_special_requests : int 
    total_guests : int 
    total_stay : int 


#HOME ROUTE 

@app.get("/")
def home():
    return{"message":"Hotel Booking Cancellation Prediction API is running"} 


# PREDICTION ENDPOINT

@app.post("/predict")
def predict(data: BookingInput):

    input_dict = data.dict()

    # CONVERT ENUM VALUES TO STRING VALUES
    for key in input_dict:
        if hasattr(input_dict[key], "value"):
            input_dict[key] = input_dict[key].value

    # CONVERT YES/NO TO 1/0
    if input_dict["is_repeated_guest"] == "Yes":
        input_dict["is_repeated_guest"] = 1
    else:
        input_dict["is_repeated_guest"] = 0

    # APPLY LABEL ENCODERS
    for col in encoders:
        input_dict[col] = encoders[col].transform([input_dict[col]])[0]

    # ARRANGE FEATURES
    input_data = np.array([[
        input_dict["hotel"],
        input_dict["lead_time"],
        input_dict["arrival_date_month"],
        input_dict["meal"],
        input_dict["country"],
        input_dict["market_segment"],
        input_dict["distribution_channel"],
        input_dict["is_repeated_guest"],
        input_dict["previous_cancellations"],
        input_dict["previous_bookings_not_canceled"],
        input_dict["reserved_room_type"],
        input_dict["assigned_room_type"],
        input_dict["booking_changes"],
        input_dict["deposit_type"],
        input_dict["customer_type"],
        input_dict["adr"],
        input_dict["required_car_parking_spaces"],
        input_dict["total_of_special_requests"],
        input_dict["total_guests"],
        input_dict["total_stay"]
    ]])

    prediction = model.predict(input_data)[0]

    result = "Booking will be Cancelled" if prediction == 1 else "Booking will NOT be Cancelled"

    return {
        "prediction": int(prediction),
        "result": result
    }
