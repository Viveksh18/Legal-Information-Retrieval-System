require("dotenv").config();
const nodemailer = require("nodemailer");

const transporter = nodemailer.createTransport({
  service: "gmail",
  auth: {
    user: process.env.EMAIL_USER,
    pass: process.env.EMAIL_PASS,
  },
});

transporter.sendMail({
  from: process.env.EMAIL_USER,
  to: "sudhasharma14354@gmail.com",
  subject: "Kidnapping",
  text: "are yaar email htano bhul go haaahhhhhhh",
})
.then(() => console.log("Email sent"))
.catch(err => console.log("Error:", err));