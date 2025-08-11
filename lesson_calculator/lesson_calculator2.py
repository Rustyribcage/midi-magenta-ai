from flask import Flask, render_template_string
import os

app = Flask(__name__)

# HTML template for the calculator
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🎸 Guitar Lesson Calculator</title>
    <style>
        body {
            font-family: 'Arial', sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        .container {
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        h1 {
            text-align: center;
            color: #2c3e50;
            margin-bottom: 30px;
            font-size: 2.5em;
        }
        .input-group {
            margin-bottom: 20px;
            display: flex;
            align-items: center;
            gap: 15px;
        }
        label {
            font-weight: bold;
            color: #34495e;
            min-width: 150px;
        }
        input[type="number"] {
            padding: 10px;
            border: 2px solid #bdc3c7;
            border-radius: 8px;
            font-size: 16px;
            width: 100px;
            text-align: center;
        }
        input[type="number"]:focus {
            outline: none;
            border-color: #3498db;
            box-shadow: 0 0 10px rgba(52, 152, 219, 0.3);
        }
        .rate-display {
            text-align: center;
            font-size: 1.2em;
            color: #27ae60;
            font-weight: bold;
            margin: 20px 0;
            padding: 15px;
            background: #ecf0f1;
            border-radius: 8px;
        }
        .button-group {
            text-align: center;
            margin: 30px 0;
        }
        button {
            padding: 12px 25px;
            margin: 0 10px;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            font-weight: bold;
            cursor: pointer;
            transition: all 0.3s ease;
        }
        .calculate-btn {
            background: #3498db;
            color: white;
        }
        .calculate-btn:hover {
            background: #2980b9;
            transform: translateY(-2px);
        }
        .clear-btn {
            background: #e74c3c;
            color: white;
        }
        .clear-btn:hover {
            background: #c0392b;
            transform: translateY(-2px);
        }
        .results {
            margin-top: 30px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 10px;
            border-left: 5px solid #3498db;
            white-space: pre-line;
            font-family: 'Courier New', monospace;
            font-size: 14px;
            line-height: 1.6;
            min-height: 200px;
        }
        .error {
            color: #e74c3c;
            font-weight: bold;
        }
        .success {
            color: #27ae60;
        }
        .status {
            text-align: center;
            margin-top: 15px;
            font-style: italic;
            color: #7f8c8d;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎸 Guitar Lesson Invoice Calculator</h1>
        
        <form id="calculatorForm">
            <div class="input-group">
                <label for="lesson30">30-minute lessons:</label>
                <input type="number" id="lesson30" name="lesson30" value="0" min="0">
            </div>
            
            <div class="input-group">
                <label for="lesson45">45-minute lessons:</label>
                <input type="number" id="lesson45" name="lesson45" value="0" min="0">
            </div>
            
            <div class="input-group">
                <label for="lesson60">60-minute lessons:</label>
                <input type="number" id="lesson60" name="lesson60" value="0" min="0">
            </div>
            
            <div class="rate-display">
                💰 Hourly Rate: $48.00
            </div>
            
            <div class="button-group">
                <button type="button" class="calculate-btn" onclick="calculate()">Calculate Invoice</button>
                <button type="button" class="clear-btn" onclick="clearForm()">Clear All</button>
            </div>
        </form>
        
        <div class="results" id="results">
Enter lesson counts and click "Calculate Invoice"
        </div>
        
        <div class="status" id="status">Ready</div>
    </div>

    <script>
        function calculate() {
            const lesson30 = parseInt(document.getElementById('lesson30').value) || 0;
            const lesson45 = parseInt(document.getElementById('lesson45').value) || 0;
            const lesson60 = parseInt(document.getElementById('lesson60').value) || 0;
            
            // Validate inputs
            if (lesson30 < 0 || lesson45 < 0 || lesson60 < 0) {
                document.getElementById('results').innerHTML = '❌ Error: Please enter non-negative numbers for all lesson types.';
                document.getElementById('status').innerHTML = 'Error: Invalid input';
                return;
            }
            
            // Calculate totals
            const totalMinutes = lesson30 * 30 + lesson45 * 45 + lesson60 * 60;
            const totalHours = totalMinutes / 60;
            const hourlyRate = 48.00;
            const totalPay = totalHours * hourlyRate;
            
            // Format result
            const result = `🎸 GUITAR LESSON INVOICE CALCULATOR

📊 LESSON BREAKDOWN:
   • 30-minute lessons: ${lesson30}
   • 45-minute lessons: ${lesson45}
   • 60-minute lessons: ${lesson60}

⏱️ TIME SUMMARY:
   • Total teaching time: ${totalMinutes} minutes (${totalHours.toFixed(2)} hours)

💰 PAYMENT DETAILS:
   • Hourly rate: $${hourlyRate.toFixed(2)}
   • Total pay: $${totalPay.toFixed(2)} USD

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━`;
            
            document.getElementById('results').innerHTML = result;
            document.getElementById('status').innerHTML = `✅ Calculated: $${totalPay.toFixed(2)} for ${totalHours.toFixed(2)} hours`;
        }
        
        function clearForm() {
            document.getElementById('lesson30').value = '0';
            document.getElementById('lesson45').value = '0';
            document.getElementById('lesson60').value = '0';
            document.getElementById('results').innerHTML = 'Enter lesson counts and click "Calculate Invoice"';
            document.getElementById('status').innerHTML = 'Ready';
        }
        
        // Add keyboard shortcuts
        document.addEventListener('keydown', function(event) {
            if (event.ctrlKey && event.key === 'Enter') {
                calculate();
            }
        });
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

# The calculation is done entirely in JavaScript on the client side
# No server-side calculation needed for this simple calculator

def main():
    """Main function to run the web application"""
    print("🎸 Starting Guitar Lesson Calculator...")
    print("📱 Open your web browser and go to: http://localhost:5001")
    print("🔄 Press Ctrl+C to stop the server")
    print("-" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5001)

if __name__ == "__main__":
    main() 