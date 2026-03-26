const Otp = require("../models/Otp");
const bcrypt = require("bcryptjs");
const nodemailer = require("nodemailer");

const transporter = nodemailer.createTransport({
  service: "gmail",
  auth: {
    user: process.env.EMAIL_USER,
    pass: process.env.EMAIL_PASS,
  },
});

function generateOTP() {
  return Math.floor(100000 + Math.random() * 900000).toString();
}

const sendOTP = async (email, type, userData = {}) => {
  const otp = generateOTP();
  const hashedOTP = await bcrypt.hash(otp, 10);
  const expiresAt = new Date(Date.now() + 5 * 60 * 1000);

  await Otp.deleteMany({ email, type });

  await Otp.create({
    email,
    otp: hashedOTP,
    type,
    expiresAt,
    verified: false,
    tempUser: {
      name: userData.name || "",
      password: userData.password || "",
    },
  });

  await transporter.sendMail({
    from: process.env.EMAIL_USER,
    to: email,
    subject: "Your OTP Code",
    text: `Your OTP is ${otp}. It will expire in 5 minutes.`,
  });

  return true;
};

const verifyOTP = async (email, otp, type) => {
  const record = await Otp.findOne({ email, type });

  if (!record) {
    return { success: false, message: "OTP not found" };
  }

  if (record.verified) {
    return { success: false, message: "OTP already used" };
  }

  if (record.expiresAt < new Date()) {
    return { success: false, message: "OTP expired" };
  }

  const isMatch = await bcrypt.compare(otp, record.otp);

  if (!isMatch) {
    return { success: false, message: "Invalid OTP" };
  }

  record.verified = true;
  await record.save();

  return { success: true, record };
};

module.exports = { sendOTP, verifyOTP };