# Hotel Booking Cancellation Prediction API

This project is a **FastAPI application** that predicts whether a hotel booking will be cancelled using a trained machine learning model.

## Live Deployment

You can access the live API here:
https://hotel-booking-cancellation-api.onrender.com/docs 

## Features

- Predict if a booking will be cancelled
- Interactive Swagger UI for testing
- Handles categorical and numerical inputs

## Usage

Send a `POST` request to `/predict` with JSON input like this:

```json
{
  "hotel": "City Hotel",
  "lead_time": 30,
  "arrival_date_month": 6,
  "meal": "BB",
  "country": "PRT",
  "market_segment": "Direct",
  "distribution_channel": "Direct",
  "is_repeated_guest": "No",
  "previous_cancellations": 0,
  "previous_bookings_not_canceled": 0,
  "reserved_room_type": "A",
  "assigned_room_type": "A",
  "booking_changes": 0,
  "deposit_type": "No Deposit",
  "customer_type": "Transient",
  "adr": 100.0,
  "required_car_parking_spaces": 0,
  "total_of_special_requests": 1,
  "total_guests": 2,
  "total_stay": 3
}


The API will return a JSON response like:

{
  "prediction": 0,
  "result": "Booking will NOT be Cancelled"
}
