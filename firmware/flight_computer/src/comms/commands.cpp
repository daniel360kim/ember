#include "commands.h"

namespace comms {

namespace {

void SendAck(Transport& t, proto::MsgType cmd, proto::AckStatus status) {
  proto::Ack ack{static_cast<uint8_t>(cmd), static_cast<uint8_t>(status)};
  t.Send(proto::MsgType::kAck, ack);
}

}  // namespace

void CommandDispatcher::Handle(Transport& t) {
  const proto::FrameParser& p = t.parser();
  const proto::MsgType type = p.type();
  using proto::AckStatus;
  using proto::MsgType;

  AckStatus status = AckStatus::kOk;

  switch (type) {
    case MsgType::kCmdPing:
      break;  // Ack alone is the pong

    case MsgType::kCmdArm: {
      proto::CmdArm cmd{};
      // The magic is a deliberate-intent check: a truncated/garbled frame or a
      // stray click can't arm the vehicle.
      if (!p.Get(&cmd) || cmd.magic != proto::ARM_MAGIC) {
        status = AckStatus::kBadMagic;
      } else {
        status = actions_.Arm();
      }
      break;
    }

    case MsgType::kCmdDisarm:
      status = actions_.Disarm();
      break;

    case MsgType::kCmdDeployTest: {
      proto::CmdDeployTest cmd{};
      if (!p.Get(&cmd) || cmd.magic != proto::DEPLOY_MAGIC) {
        status = AckStatus::kBadMagic;
      } else {
        status = actions_.DeployTest();
      }
      break;
    }

    case MsgType::kCmdStatusReq:
      status = actions_.RequestStatus();
      break;

    case MsgType::kCmdPidSet: {
      proto::CmdPidSet cmd{};
      status = p.Get(&cmd) ? actions_.SetPid(cmd) : AckStatus::kBadParam;
      break;
    }

    case MsgType::kCmdPidGet: {
      proto::CmdPidGet cmd{};
      proto::PidGains gains{};
      if (!p.Get(&cmd)) {
        status = AckStatus::kBadParam;
      } else {
        status = actions_.GetPid(cmd.axis, &gains);
        if (status == AckStatus::kOk)
          t.Send(MsgType::kPidGains, gains);
      }
      break;
    }

    case MsgType::kCmdServoTest: {
      proto::CmdServoTest cmd{};
      status = p.Get(&cmd) ? actions_.ServoTest(cmd.servo, cmd.angle_cdeg) : AckStatus::kBadParam;
      break;
    }

    case MsgType::kCmdGimbalJog: {
      proto::CmdGimbalJog cmd{};
      status = p.Get(&cmd) ? actions_.GimbalJog(cmd.x_cdeg, cmd.y_cdeg) : AckStatus::kBadParam;
      break;
    }

    case MsgType::kCmdAltZero:
      status = actions_.AltZero();
      break;

    case MsgType::kCmdTelemRate: {
      proto::CmdTelemRate cmd{};
      status = p.Get(&cmd) ? actions_.SetTelemRate(cmd.hz) : AckStatus::kBadParam;
      break;
    }

    case MsgType::kCmdLogList:
      status = t.IsUsb() ? actions_.StartLogList() : AckStatus::kNotSupported;
      break;

    case MsgType::kCmdLogRead: {
      proto::CmdLogRead cmd{};
      if (!t.IsUsb()) {
        status = AckStatus::kNotSupported;
      } else {
        status = p.Get(&cmd) ? actions_.StartLogRead(cmd.index) : AckStatus::kBadParam;
      }
      break;
    }

    case MsgType::kCmdTestRun: {
      proto::CmdTestRun cmd{};
      status = p.Get(&cmd) ? actions_.RunTest(cmd.test_id) : AckStatus::kBadParam;
      break;
    }

    case MsgType::kCmdTestList:
      status = actions_.ListTests();
      break;

    case MsgType::kCmdCalGet: {
      proto::CmdCalGet cmd{};
      proto::CalData cal{};
      if (!p.Get(&cmd)) {
        status = AckStatus::kBadParam;
      } else {
        status = actions_.GetCal(cmd.servo, &cal);
        if (status == AckStatus::kOk)
          t.Send(MsgType::kCalData, cal);
      }
      break;
    }

    case MsgType::kCmdCalSet: {
      proto::CmdCalSet cmd{};
      status = p.Get(&cmd) ? actions_.SetCal(cmd) : AckStatus::kBadParam;
      break;
    }

    case MsgType::kCmdServoRaw: {
      proto::CmdServoRaw cmd{};
      status = p.Get(&cmd) ? actions_.ServoRaw(cmd.servo, cmd.angle_cdeg) : AckStatus::kBadParam;
      break;
    }

    case MsgType::kCmdMountGet: {
      proto::MountData mount{};
      status = actions_.GetMount(&mount);
      if (status == AckStatus::kOk)
        t.Send(MsgType::kMountData, mount);
      break;
    }

    case MsgType::kCmdMountSet: {
      proto::CmdMountSet cmd{};
      status = p.Get(&cmd) ? actions_.SetMount(cmd) : AckStatus::kBadParam;
      break;
    }

    default:
      status = AckStatus::kUnknownCmd;
      break;
  }

  SendAck(t, type, status);
}

}  // namespace comms
